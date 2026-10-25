import torch
import torch.nn as nn
from torch.nn import functional as F
from open_clip_lib import create_model_and_transforms, HFTokenizer, get_mean_std
from typing import Optional
from .layers import PVL_Adapter
from .scale_block import ScaleBlock
from .foreground_alignment import (
    EMAForegroundPrototypeBank,
    foreground_alignment_loss,
    masked_foreground_features,
)
from .mail_agent import MAILFusionAgents
from .anchor_weight import BoundedAnchorWeight
import os
from huggingface_hub import hf_hub_download

def download_checkpoint(filename: str):

    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    local_path = os.path.join(ckpt_dir, filename)

    if os.path.isfile(local_path):
        print(f"Found checkpoint: {local_path}")
        return local_path

    print(f"Checkpoint not found. Downloading {filename} from Hugging Face...")

    hf_hub_download(
        repo_id="TahaKoleilat/MedCLIPSeg",
        repo_type="model",
        filename=f"checkpoints/{filename}",
        local_dir=".",
        local_dir_use_symlinks=False,
    )

    print(f"Downloaded checkpoint to {local_path}")
    return local_path

def load_unimedclip_to_device(cfg):
    
    if(cfg.MODEL.BACKBONE == "ViT-B/16"):
        model_name = 'ViT-B-16-quickgelu' # available pretrained weights ['ViT-L-14-336-quickgelu', 'ViT-B-16-quickgelu']
        pretrained_weights = download_checkpoint("unimed_clip_vit_b16.pt")

    elif(cfg.MODEL.BACKBONE == "ViT-L/14"):
        model_name = 'ViT-L-14-336-quickgelu' # available pretrained weights ['ViT-L-14-336-quickgelu', 'ViT-B-16-quickgelu']
        pretrained_weights = download_checkpoint("unimed_clip_vit_l14_base_text_encoder.pt")

    else:
        raise NotImplementedError(f"Backbone {cfg.MODEL.BACKBONE} not implemented.")
    
    text_encoder_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract" # available pretrained weights ["microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract", "microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract"]
    mean, std = get_mean_std()
    device=cfg.MODEL.DEVICE
    # Load pretrained model with transforms
    model, _, _ = create_model_and_transforms(
        model_name,
        pretrained_weights,
        precision='amp',
        device=device,
        force_quick_gelu=True,
        mean=mean, std=std,
        inmem=True,
        text_encoder_name=text_encoder_name,)

    return model.to(device).eval()

class CustomCLIP(nn.Module):
    def __init__(self, cfg, clip_model, output_hidden_states=False):
        super(CustomCLIP, self).__init__()

        self.cfg = cfg
        self.vision_model = clip_model.visual
        self.text_model = clip_model.text_encoder
        self.logit_scale = clip_model.logit_scale
        self.temperature = cfg.MODEL.TEMPERATURE
        self.fusion_stages = cfg.MODEL.LAYERS
        
        if(cfg.MODEL.BACKBONE == "ViT-B/16"):
            self.embed_dim = 768
            self.patch_size = 16
            self.text_proj_dim = 512   

        elif(cfg.MODEL.BACKBONE == "ViT-L/14"):
            self.embed_dim = 1024
            self.patch_size = 14
            self.text_proj_dim = 768
            raise NotImplementedError("ViT-L/14 not implemented yet.")

        self.output_hidden_states = output_hidden_states
        self.dtype = self.text_model.transformer.dtype
        self.im_size = cfg.DATASET.SIZE
        self.device = cfg.MODEL.DEVICE

        self.tokenizer = HFTokenizer(
                            "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
                            context_length=256,
                            **{},)
        
        adapter_channels = cfg.MODEL.ADAPTER_DIM
        self.num_upscale = cfg.MODEL.NUM_UPSCALE
        self.beta = cfg.MODEL.BETA
        self.gate_init = cfg.MODEL.GATE_INIT
        self.mail_enabled = bool(cfg.MAIL.ENABLED)
        self.mail_start_layer = int(cfg.MAIL.START_LAYER)
        self.mail_end_layer = int(cfg.MAIL.END_LAYER)
        self.mail_strength = 1.0
        configured_ranks = cfg.MAIL.get("LAYER_RANKS", None)
        configured_gates = cfg.MAIL.get("LAYER_GATES", None)
        if configured_ranks is None:
            configured_ranks = [int(cfg.MAIL.RANK)] * len(self.fusion_stages)
        if configured_gates is None:
            configured_gates = [1.0] * len(self.fusion_stages)
        if len(configured_ranks) != len(self.fusion_stages):
            raise ValueError("MAIL.LAYER_RANKS must align with MODEL.LAYERS")
        if len(configured_gates) != len(self.fusion_stages):
            raise ValueError("MAIL.LAYER_GATES must align with MODEL.LAYERS")
        self.mail_layer_ranks = tuple(int(rank) for rank in configured_ranks)
        self.mail_layer_gates = tuple(float(gate) for gate in configured_gates)
        if any(rank < 1 for rank in self.mail_layer_ranks):
            raise ValueError("MAIL layer ranks must be positive")
        if any(not 0.0 <= gate <= 1.0 for gate in self.mail_layer_gates):
            raise ValueError("MAIL layer gates must be between 0 and 1")
        self.prototype_enabled = bool(cfg.FG_ALIGN.get("PROTOTYPE_ENABLED", False))
        self.prototype_use_in_alignment = bool(
            cfg.FG_ALIGN.get("PROTOTYPE_USE_IN_ALIGNMENT", False)
        )
        self.prototype_inject_visual = bool(
            cfg.FG_ALIGN.get("PROTOTYPE_INJECT_VISUAL", False)
        )
        self.prototype_strength = 1.0
        self.anchor_enabled = float(cfg.FG_ALIGN.get("ANCHOR_WEIGHT", 0.0)) > 0.0
        self.anchor_diagnostics_enabled = bool(
            cfg.FG_ALIGN.get("ANCHOR_DIAGNOSTICS", False)
        )
        self.last_anchor_loss = None
        self.last_anchor_drift = None
        self.anchor_weight_controller = BoundedAnchorWeight(
            initial_weight=float(cfg.FG_ALIGN.get("ANCHOR_WEIGHT", 0.0)),
            learnable=bool(cfg.FG_ALIGN.get("ANCHOR_LEARNABLE", False)),
            max_relative_delta=float(
                cfg.FG_ALIGN.get("ANCHOR_MAX_RELATIVE_DELTA", 0.5)
            ),
            regularization_weight=float(
                cfg.FG_ALIGN.get("ANCHOR_PARAM_REG_WEIGHT", 0.0)
            ),
        )
        self.prototype_layers = tuple(
            int(layer) for layer in cfg.FG_ALIGN.get("PROTOTYPE_LAYERS", [8, 9, 10])
        )
        if self.prototype_enabled:
            if not bool(cfg.FG_ALIGN.ENABLED):
                raise ValueError("EMA foreground prototypes require FG_ALIGN.ENABLED")
            if not self.prototype_layers:
                raise ValueError("FG_ALIGN.PROTOTYPE_LAYERS cannot be empty")
            missing_layers = set(self.prototype_layers) - set(self.fusion_stages)
            if missing_layers:
                raise ValueError(
                    "Prototype layers must be fusion stages; missing "
                    f"{sorted(missing_layers)} from MODEL.LAYERS"
                )
            self.prototype_layer_slots = {
                layer: slot for slot, layer in enumerate(self.prototype_layers)
            }
            self.prototype_bank = EMAForegroundPrototypeBank(
                num_layers=len(self.prototype_layers),
                visual_dim=self.embed_dim,
                alignment_dim=self.text_proj_dim,
                momentum=float(cfg.FG_ALIGN.get("PROTOTYPE_MOMENTUM", 0.99)),
                gate_init=float(cfg.FG_ALIGN.get("PROTOTYPE_GATE_INIT", 0.0)),
                max_gate=float(cfg.FG_ALIGN.get("PROTOTYPE_MAX_GATE", 0.15)),
            )
        else:
            self.prototype_layer_slots = {}
            self.prototype_bank = None
        configured_injection_points = getattr(
            cfg.MAIL,
            "INJECTION_POINTS",
            list(MAILFusionAgents.INJECTION_POINTS),
        )
        if isinstance(configured_injection_points, str):
            configured_injection_points = [configured_injection_points]
        self.mail_injection_points = frozenset(configured_injection_points)
        unknown_injection_points = (
            self.mail_injection_points - set(MAILFusionAgents.INJECTION_POINTS)
        )
        if unknown_injection_points:
            raise ValueError(
                "Unknown MAIL injection points: "
                f"{sorted(unknown_injection_points)}"
            )
        if self.mail_enabled and not self.mail_injection_points:
            raise ValueError("MAIL requires at least one injection point")
        self.mail_agents = nn.ModuleList([
            MAILFusionAgents(
                self.embed_dim,
                self.embed_dim,
                self.mail_layer_ranks[stage_index],
                bounded=bool(cfg.MAIL.BOUNDED),
                max_scale_delta=float(cfg.MAIL.MAX_SCALE_DELTA),
                max_bias=float(cfg.MAIL.MAX_BIAS),
            )
            for stage_index, _ in enumerate(self.fusion_stages)
        ]) if self.mail_enabled else nn.ModuleList()
        
        self.mask_head = nn.Sequential(
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
        )

        self.upscale = nn.Sequential(
            *[ScaleBlock(self.text_proj_dim) for _ in range(self.num_upscale)],
        )

        self.pvl_adapters = nn.ModuleList([
            PVL_Adapter(in_channels_vis=self.embed_dim, in_channels_txt=self.embed_dim, adapter_channels=adapter_channels, 
                            beta=self.beta, gate_init=self.gate_init)
            for _ in range(len(self.fusion_stages))
        ])

    def set_mail_strength(self, strength):
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError("MAIL strength must be between 0 and 1")
        self.mail_strength = strength

    def set_prototype_strength(self, strength):
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError("prototype strength must be between 0 and 1")
        self.prototype_strength = strength

    def set_anchor_base_weight(self, weight):
        self.anchor_weight_controller.set_base_weight(weight)

    def current_anchor_weight(self):
        return self.anchor_weight_controller()

    def anchor_parameter_regularization(self):
        return self.anchor_weight_controller.regularization()

    def mail_identity_regularization(self):
        if not self.mail_enabled:
            return next(self.parameters()).sum() * 0.0
        active_terms = [
            agents.identity_regularization(self.mail_injection_points)
            for layer_index, agents in zip(self.fusion_stages, self.mail_agents)
            if (
                self.mail_start_layer <= layer_index <= self.mail_end_layer
                and self.mail_layer_gates[self.fusion_stages.index(layer_index)] > 0.0
            )
        ]
        if not active_terms:
            raise ValueError("MAIL layer range does not include any fusion stage")
        return torch.stack(active_terms).mean()

    def encode_text_image(
        self,
        tokenized_prompts,
        text_prompts,
        image,
        attention_mask: Optional[torch.LongTensor] = None,
        foreground_mask=None,
        update_prototypes=False,
    ):

        if attention_mask is None:
            attention_mask = (tokenized_prompts != self.text_model.config.pad_token_id).long()

        x_txt = self.text_model.transformer.embeddings(
            inputs_embeds=text_prompts
        )

        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(self.dtype).min

        x_img = self.vision_model.conv1(image)
        x_img = x_img.reshape(x_img.shape[0], x_img.shape[1], -1)  # shape = [*, width, grid ** 2]
        x_img = x_img.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x_img = torch.cat(
            [self.vision_model.class_embedding.to(x_img.dtype) + torch.zeros(x_img.shape[0], 1, x_img.shape[-1], dtype=x_img.dtype, device=x_img.device),
             x_img], dim=1)  # shape = [*, grid ** 2 + 1, width]

        x_img = x_img + self.vision_model.positional_embedding.to(x_img.dtype)
        x_img = self.vision_model.ln_pre(x_img)
        x_img = x_img.permute(1, 0, 2)  # NLD -> LND

        hidden_states = []

        for i, (block, layer) in enumerate(zip(self.vision_model.transformer.resblocks,self.text_model.transformer.encoder.layer)):

            if(i in self.fusion_stages):
                stage_index = self.fusion_stages.index(i)
                mail_active = (
                    self.mail_enabled
                    and self.mail_start_layer <= i <= self.mail_end_layer
                    and self.mail_layer_gates[stage_index] > 0.0
                )
                mail_stage_strength = (
                    self.mail_strength * self.mail_layer_gates[stage_index]
                )
                x_img_batch = x_img.transpose(1, 0)
                if self.prototype_enabled and i in self.prototype_layer_slots:
                    prototype_slot = self.prototype_layer_slots[i]
                    prototype_source = x_img_batch[:, 1:, :]
                    if self.prototype_inject_visual:
                        x_img_batch = self.prototype_bank.inject_visual(
                            x_img_batch,
                            prototype_slot,
                            strength=self.prototype_strength,
                            eps=float(self.cfg.FG_ALIGN.EPS),
                        )
                    if (
                        update_prototypes
                        and self.prototype_inject_visual
                        and foreground_mask is not None
                    ):
                        foreground_features, valid = masked_foreground_features(
                            prototype_source,
                            foreground_mask,
                            (image.shape[-2] // self.patch_size,
                             image.shape[-1] // self.patch_size),
                            eps=float(self.cfg.FG_ALIGN.EPS),
                        )
                        self.prototype_bank.update_visual(
                            prototype_slot, foreground_features.detach(), valid
                        )
                if mail_active and "pre_pvl" in self.mail_injection_points:
                    x_img_batch, x_txt = self.mail_agents[stage_index].pre_pvl(
                        x_img_batch, x_txt, strength=mail_stage_strength
                    )

                vis_pvl, txt_pvl = self.pvl_adapters[stage_index](x_img_batch, x_txt)
                if mail_active and "pvl_output" in self.mail_injection_points:
                    vis_pvl, txt_pvl = self.mail_agents[stage_index].pvl_output(
                        vis_pvl, txt_pvl, strength=mail_stage_strength
                    )

                x_txt = x_txt + txt_pvl
                x_img_batch = x_img_batch + vis_pvl
                if mail_active and "pre_encoder" in self.mail_injection_points:
                    x_img_batch, x_txt = self.mail_agents[stage_index].pre_encoder(
                        x_img_batch, x_txt, strength=mail_stage_strength
                    )
                x_img = x_img_batch.transpose(1, 0)

            x_img = block(x_img)
            x_txt = layer(x_txt, attention_mask=extended_attention_mask)

            hidden_states.append(x_img)
            x_txt = x_txt[0]
            if (
                i in self.fusion_stages
                and mail_active
                and "post_encoder" in self.mail_injection_points
            ):
                x_img_batch, x_txt = self.mail_agents[stage_index].post_encoder(
                    x_img.transpose(1, 0), x_txt, strength=mail_stage_strength
                )
                x_img = x_img_batch.transpose(1, 0)

        x_img = x_img.permute(1, 0, 2)  # LND -> NLD

        x_img = self.vision_model.ln_post(x_img)

        if self.vision_model.proj is not None:
            x_img = x_img @ self.vision_model.proj

        pooled_out = x_txt[:, 0, :]
        projected = self.text_model.proj(pooled_out)
        x_txt = self.text_model.proj(x_txt)

        if self.output_hidden_states:
            return x_img, hidden_states, projected
        else:
            return x_img, projected

    @torch.no_grad()
    def encode_frozen_text_anchor(self, tokenized_prompts, text_prompts):
        """Encode the pretrained text-only reference without PVL or MAIL."""
        attention_mask = (
            tokenized_prompts != self.text_model.config.pad_token_id
        ).long()
        extended_attention_mask = attention_mask[:, None, None, :].to(dtype=self.dtype)
        extended_attention_mask = (
            1.0 - extended_attention_mask
        ) * torch.finfo(self.dtype).min
        was_training = self.text_model.training
        self.text_model.eval()
        try:
            x_txt = self.text_model.transformer.embeddings(inputs_embeds=text_prompts)
            for layer in self.text_model.transformer.encoder.layer:
                x_txt = layer(x_txt, attention_mask=extended_attention_mask)[0]
            return self.text_model.proj(x_txt[:, 0, :]).detach()
        finally:
            self.text_model.train(was_training)


    def compute_seg_logits(self, image_features, text_features, B, H, W):
        # text_features: [B, D]  (projected)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        seg_feats = image_features[:, 1:, :]  # [B, T_patches, C]
        seg_feats = seg_feats / seg_feats.norm(dim=-1, keepdim=True)
        # patch grid
        h_patch = H // self.patch_size
        w_patch = W // self.patch_size
        seg_feats = seg_feats.reshape(B, h_patch, w_patch, -1).permute(0,3,1,2)  # [B, C, h_patch, w_patch]

        seg_logits = torch.einsum(
            "bqc, bchw -> bqhw", self.mask_head(text_features).unsqueeze(1), self.upscale(seg_feats)
        ) 
        seg_logits = F.interpolate(seg_logits, self.im_size, mode="bilinear", align_corners=False).squeeze(1)

        return seg_logits

    def soft_cross_entropy(self, pred_logits, soft_targets):
        log_probs = F.log_softmax(pred_logits, dim=-1)
        loss = -(soft_targets * log_probs).sum(dim=-1).mean()
        return loss

    def forward(
        self,
        image,
        text,
        num_samples=30,
        foreground_mask=None,
        compute_clip=True,
        return_contrastive_features=False,
        return_contrastive_features_only=False,
    ):

        B, C, H, W = image.shape

        logit_scale = self.logit_scale.exp()

        tokenized_prompts = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            prompts = self.text_model.transformer.embeddings.word_embeddings(tokenized_prompts).type(self.dtype)
        
        # regular forward
        image_features, text_features = self.encode_text_image(
            tokenized_prompts,
            prompts,
            image,
            foreground_mask=foreground_mask,
            update_prototypes=(
                self.training
                and self.prototype_enabled
                and foreground_mask is not None
            ),
        )

        normalized_patches = F.normalize(image_features[:, 1:, :], p=2, dim=-1)
        patch_mean = normalized_patches.mean(dim=1)
        if return_contrastive_features_only:
            return patch_mean, text_features

        seg_logits = self.compute_seg_logits(image_features, text_features, 
                                             B,H,W)

        if(self.training):

            if compute_clip:
                logits_per_image = (patch_mean @ text_features.T) / self.temperature
                logits_per_text = (text_features @ patch_mean.T) / self.temperature
                with torch.no_grad():
                    text_sim = (text_features @ text_features.T) / self.temperature
                    text_sim = text_sim / text_sim.norm(dim=-1, keepdim=True)
                    soft_targets = F.softmax(text_sim, dim=-1)
                loss_i2t = self.soft_cross_entropy(logits_per_image, soft_targets)
                loss_t2i = self.soft_cross_entropy(logits_per_text, soft_targets.T)
                clip_loss = (loss_i2t + loss_t2i) / 2
            else:
                clip_loss = patch_mean.sum() * 0.0
            if self.cfg.FG_ALIGN.ENABLED:
                if foreground_mask is None:
                    raise ValueError("foreground_mask is required when FG_ALIGN.ENABLED is true")
                self.last_anchor_loss = None
                self.last_anchor_drift = None
                alignment_prototype = None
                if (
                    self.prototype_enabled
                    and self.prototype_use_in_alignment
                    and bool(self.prototype_bank.alignment_initialized)
                ):
                    alignment_prototype = self.prototype_bank.alignment_prototype
                anchor_weight = self.current_anchor_weight()
                text_anchor_features = None
                if self.anchor_enabled or self.anchor_diagnostics_enabled:
                    text_anchor_features = self.encode_frozen_text_anchor(
                        tokenized_prompts, prompts
                    )
                    _, anchor_valid = masked_foreground_features(
                        image_features[:, 1:, :],
                        foreground_mask,
                        (H // self.patch_size, W // self.patch_size),
                        eps=float(self.cfg.FG_ALIGN.EPS),
                    )
                    if bool(anchor_valid.any()):
                        normalized_text = F.normalize(
                            text_features[anchor_valid], p=2, dim=-1,
                            eps=float(self.cfg.FG_ALIGN.EPS)
                        )
                        normalized_anchor = F.normalize(
                            text_anchor_features[anchor_valid].detach(), p=2, dim=-1,
                            eps=float(self.cfg.FG_ALIGN.EPS)
                        )
                        self.last_anchor_loss = (
                            1.0 - (normalized_text * normalized_anchor).sum(dim=-1)
                        ).mean()
                        self.last_anchor_drift = float(
                            self.last_anchor_loss.detach().cpu()
                        )
                fg_align_loss = foreground_alignment_loss(
                    patch_features=image_features[:, 1:, :],
                    text_features=text_features,
                    masks=foreground_mask,
                    patch_grid=(H // self.patch_size, W // self.patch_size),
                    stop_gradient_visual=bool(self.cfg.FG_ALIGN.STOP_GRAD_VISUAL),
                    eps=float(self.cfg.FG_ALIGN.EPS),
                    prototype=alignment_prototype,
                    prototype_blend=float(
                        self.cfg.FG_ALIGN.get("PROTOTYPE_TARGET_BLEND", 0.5)
                    ),
                    prototype_strength=self.prototype_strength,
                    text_anchor_features=text_anchor_features,
                    anchor_weight=anchor_weight,
                    rank_weight=float(self.cfg.FG_ALIGN.get("RANK_WEIGHT", 0.0)),
                    rank_margin=float(self.cfg.FG_ALIGN.get("RANK_MARGIN", 0.1)),
                    background_orth_weight=float(
                        self.cfg.FG_ALIGN.get("BACKGROUND_ORTH_WEIGHT", 0.0)
                    ),
                    background_orth_margin=float(
                        self.cfg.FG_ALIGN.get("BACKGROUND_ORTH_MARGIN", 0.0)
                    ),
                )
                fg_align_loss = (
                    fg_align_loss + self.anchor_parameter_regularization()
                )
                if self.prototype_enabled and self.prototype_use_in_alignment:
                    foreground_features, valid = masked_foreground_features(
                        image_features[:, 1:, :],
                        foreground_mask,
                        (H // self.patch_size, W // self.patch_size),
                        eps=float(self.cfg.FG_ALIGN.EPS),
                    )
                    self.prototype_bank.update_alignment(
                        foreground_features.detach(), valid
                    )
                outputs = (seg_logits, clip_loss, fg_align_loss)
                if return_contrastive_features:
                    outputs += (patch_mean, text_features)
                return outputs

            outputs = (seg_logits, clip_loss)
            if return_contrastive_features:
                outputs += (patch_mean, text_features)
            return outputs
        
        else:

            seg_samples = []
            for _ in range(num_samples):
                image_features, text_features = self.encode_text_image(
                    tokenized_prompts, prompts, image
                )
                seg_logits = self.compute_seg_logits(image_features, text_features, B, H, W)
                seg_samples.append(seg_logits)

            seg_samples = torch.stack(seg_samples, dim=0)  # [N, B, C, H, W]

            return seg_samples      

def build_medclipseg_unimedclip(cfg):

    print(f"Loading UniMedCLIP (backbone: {cfg.MODEL.BACKBONE})")
    clip_model = load_unimedclip_to_device(cfg)

    clip_model.float()

    print("Building custom UniMedCLIP")
    model = CustomCLIP(cfg, clip_model)

    print("Turning off gradients in both the image and the text encoder")

    for name, param in model.named_parameters():

        if "pvl_adapters" in name:
            param.requires_grad_(True)
        elif "mail_agents" in name:
            param.requires_grad_(True)
        elif "prototype_bank" in name:
            param.requires_grad_(True)
        elif "anchor_weight_controller" in name:
            param.requires_grad_(True)
        elif "mask_head" in name:
            param.requires_grad_(True)
        elif "upscale" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    return model
