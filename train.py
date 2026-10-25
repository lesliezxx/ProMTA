import torch
import monai
from tqdm import tqdm
from statistics import mean
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets.dataloader import DatasetSegmentation, RandomGenerator, ValGenerator
from trainers import build_medclipseg_unimedclip
from trainers.gradient_cache import cached_soft_contrastive_loss
from trainers.mail_agent import mail_strength_at_epoch
from trainers.anchor_weight import anchor_weight_at_epoch
import os
import argparse
import random
import numpy as np
from torch.nn.modules.loss import BCEWithLogitsLoss
import logging
import copy
from utils.main_utils import load_cfg_from_cfg_file, read_text

def set_random_seed(seed, *, strict_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if strict_deterministic:
        torch.use_deterministic_algorithms(True)

def get_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
    "--config-file",
    required=True,
    type=str,
    help="Path to config file",
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help="Whether to resume training"
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=666,
        help="Random seed for reproducibility."
    )

    parser.add_argument(
        "--data_percentage", 
        type=int, 
        default=100, 
        help="Percentage of data to use.")
    
    parser.add_argument(
        "--output-dir", 
        type=str,
        default="", 
        help="output directory")
    
    parser.add_argument(
            "opts",
            default=None,
            nargs=argparse.REMAINDER,
            help="modify config options using the command-line",
        )

    args = parser.parse_args()

    cfg = load_cfg_from_cfg_file(args.config_file)

    cfg.merge_from_list(args.opts)

    cfg.update({k: v for k, v in vars(args).items()})    

    return cfg


def print_args(args, cfg):
    logging.info("***************")
    logging.info("** Arguments **")
    logging.info("***************")
    logging.info("************")
    logging.info("** Config **")
    logging.info("************")
    logging.info(cfg)

def logger_config(log_path):
    loggerr = logging.getLogger()
    loggerr.setLevel(level=logging.INFO)
    handler = logging.FileHandler(log_path, encoding='UTF-8')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    loggerr.addHandler(handler)
    loggerr.addHandler(console)
    return loggerr

def calc_loss(low_res_logits, low_res_label_batch, ce_loss, dice_loss, cfg):
    loss_ce = ce_loss(low_res_logits, low_res_label_batch.float())
    loss_dice = dice_loss(low_res_logits, low_res_label_batch)
    loss = cfg.TRAIN.DICE_WEIGHT * loss_dice + cfg.TRAIN.CE_WEIGHT * loss_ce
    return loss


def get_fg_align_weight(cfg, epoch):
    """Warm the foreground alignment loss from zero to its configured weight."""
    if not cfg.FG_ALIGN.ENABLED:
        return 0.0
    target_weight = float(cfg.FG_ALIGN.WEIGHT)
    warmup_epochs = int(cfg.FG_ALIGN.WARMUP_EPOCHS)
    if warmup_epochs <= 1:
        return target_weight
    progress = min(1.0, max(0.0, float(epoch) / float(warmup_epochs - 1)))
    return target_weight * progress


def get_prototype_strength(cfg, epoch):
    """Warm EMA prototype influence without delaying memory accumulation."""
    if not cfg.FG_ALIGN.get("PROTOTYPE_ENABLED", False):
        return 0.0
    warmup_epochs = int(cfg.FG_ALIGN.get("PROTOTYPE_WARMUP_EPOCHS", 10))
    if warmup_epochs <= 1:
        return 1.0
    return min(1.0, max(0.0, float(epoch) / float(warmup_epochs - 1)))

# Validation function
def evaluate_validation_loss(model, val_dataloader, device):
    model.eval()
    val_losses = []
    dice_scores = []

    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validation"):
            images = batch["image"].to(device)
            masks = batch["ground_truth_mask"].to(device)
            text = batch["text_prompt"]

            logits = model(images, text=text, num_samples=1)[0]
            loss = calc_loss(logits, masks, ce_loss, dice_loss, cfg)
            val_losses.append(loss.item())

            # Compute Dice score manually
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # Add channel dimension if missing
            if preds.ndim == 3:
                preds = preds.unsqueeze(1)
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

            intersection = (preds * masks).sum(dim=(1, 2, 3))
            union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection + 1e-7) / (union + 1e-7)
            dice_scores.extend(dice.cpu().numpy())

    avg_loss = mean(val_losses)
    avg_dice = mean(dice_scores)
    model.train()
    return avg_loss, avg_dice

cfg = get_arguments()
cfg.DATASET.NAME = cfg.DATASET.NAME+f"_{cfg.data_percentage}" if cfg.data_percentage != 100 else cfg.DATASET.NAME
os.makedirs(os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}"),exist_ok = True)

logger = logger_config(os.path.join(cfg.output_dir, cfg.DATASET.NAME, "trained_models", f"seed{cfg.seed}", "log.txt"))
logger.info("************")
logger.info("** Config **")
logger.info("************")
logger.info(cfg)
if cfg.seed >= 0:
    logger.info("Setting fixed seed: {}".format(cfg.seed))
    strict_deterministic = bool(cfg.TRAIN.get("DETERMINISTIC_STRICT", False))
    set_random_seed(cfg.seed, strict_deterministic=strict_deterministic)
    logger.info(f"Strict deterministic algorithms: {strict_deterministic}")

# def worker_init_fn(worker_id):
#     random.seed(cfg.seed + worker_id)

def worker_init_fn(worker_id):
    seed = cfg.seed + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

train_generator = torch.Generator()
train_generator.manual_seed(cfg.seed)
val_generator = torch.Generator()
val_generator.manual_seed(cfg.seed + 1)

ce_loss = BCEWithLogitsLoss()
dice_loss = monai.losses.DiceLoss(
    include_background=False, 
    sigmoid=True, 
    reduction="mean"
)

train_tf = transforms.Compose([RandomGenerator(output_size=[cfg.DATASET.SIZE, cfg.DATASET.SIZE])])
val_tf = ValGenerator(output_size=[cfg.DATASET.SIZE, cfg.DATASET.SIZE])

train_text_file = f"Train_text_{cfg.data_percentage}.xlsx" if cfg.data_percentage != 100 else "Train_text.xlsx"
val_text_file = f"Val_text_{cfg.data_percentage}.xlsx" if cfg.data_percentage != 100 else "Val_text.xlsx"
train_text = read_text(cfg.DATASET.TEXT_PROMPT_PATH + train_text_file)
val_text = read_text(cfg.DATASET.TEXT_PROMPT_PATH + val_text_file)

train_dataset = DatasetSegmentation(cfg.DATASET.TRAIN_PATH, cfg.DATASET.NAME, train_text, train_tf,
                                image_size=cfg.DATASET.SIZE)
val_dataset = DatasetSegmentation(cfg.DATASET.VAL_PATH, cfg.DATASET.NAME, val_text, val_tf, image_size=cfg.DATASET.SIZE)

train_dataloader = DataLoader(train_dataset,
                            batch_size=cfg.TRAIN.BATCH_SIZE,
                            shuffle=True,
                            worker_init_fn=worker_init_fn,
                            generator=train_generator,
                            num_workers=8,
                            pin_memory=True,)

val_dataloader = DataLoader(val_dataset,
                        batch_size=cfg.TRAIN.BATCH_SIZE,
                        shuffle=False,
                        worker_init_fn=worker_init_fn,
                        generator=val_generator,
                        num_workers=8,
                        pin_memory=True)

if cfg.MODEL.CLIP_MODEL != "unimedclip":
    raise ValueError("The L7 release supports only the UniMedCLIP backbone")
model = build_medclipseg_unimedclip(cfg)

enabled = set()
for name, param in model.named_parameters():
    if param.requires_grad:
        enabled.add(name)

logger.info(f"Parameters to be updated: {enabled}")
logger.info(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

# Initialize the optimizer and scheduler for the fixed L7 configuration.
base_lr = float(cfg.TRAIN.LEARNING_RATE)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=base_lr,
)
num_epochs = cfg.TRAIN.NUM_EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs,
    eta_min=1e-4,
)

backbone_name = cfg.MODEL.BACKBONE.replace("/", "-")

results_name = (
    f"MedCLIPSeg_"
    f"{cfg.MODEL.CLIP_MODEL}_"
    f"{backbone_name}"
)
if cfg.MAIL.ENABLED:
    results_name += "_MAIL"
if cfg.FG_ALIGN.ENABLED:
    results_name += "_FGAlign"
if cfg.MAIL.ENABLED and cfg.MAIL.BOUNDED:
    results_name += "Constrained"

# Resume functionality
resume_path = os.path.join(
            cfg.output_dir,
            cfg.DATASET.NAME,
            "trained_models",
            f"seed{cfg.seed}",
            f"{results_name}_latest.pth")

start_epoch = 0
best_loss = float("inf")
best_dice = 0

# Move the model before restoring optimizer state. PyTorch casts restored
# optimizer tensors to each parameter's current device, so loading while the
# parameters are still on CPU leaves Adam's moments on CPU and breaks the
# first optimizer step after resuming on a GPU.
model.train()
model.to(cfg.MODEL.DEVICE)

if cfg.resume and os.path.exists(resume_path):
    checkpoint = torch.load(resume_path)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint.get("scheduler", {}))
    start_epoch = checkpoint["epoch"] + 1
    best_loss = checkpoint["best_loss"]
    logger.info(f"Loaded checkpoint from epoch {start_epoch}, best loss: {best_loss:.4f}")

total_loss = []

for epoch in range(start_epoch, num_epochs):
    epoch_losses = []
    epoch_seg_losses = []
    epoch_clip_losses = []
    epoch_fg_align_losses = []
    epoch_mail_reg_losses = []
    epoch_anchor_drifts = []
    epoch_anchor_grad_cosines = []
    anchor_gradient_diagnostic_done = False
    anchor_gradient_diagnostic_epochs = {1, 10, 25, 50, 100}
    fg_align_weight = get_fg_align_weight(cfg, epoch)
    mail_strength = mail_strength_at_epoch(cfg.MAIL, epoch)
    prototype_strength = get_prototype_strength(cfg, epoch)
    anchor_base_weight = anchor_weight_at_epoch(
        cfg.FG_ALIGN.get("ANCHOR_SCHEDULE", "fixed"),
        cfg.data_percentage,
        epoch,
        num_epochs,
        fixed_weight=float(cfg.FG_ALIGN.get("ANCHOR_WEIGHT", 0.0)),
        schedule_start_epoch=int(
            cfg.FG_ALIGN.get("ANCHOR_SCHEDULE_START_EPOCH", 10)
        ),
    )
    if hasattr(model, "set_mail_strength"):
        model.set_mail_strength(mail_strength)
    if hasattr(model, "set_prototype_strength"):
        model.set_prototype_strength(prototype_strength)
    if hasattr(model, "set_anchor_base_weight"):
        model.set_anchor_base_weight(anchor_base_weight)
    mail_reg_weight = (
        float(cfg.MAIL.IDENTITY_REG_WEIGHT) if cfg.MAIL.ENABLED else 0.0
    )
    accumulation_steps = int(getattr(cfg.TRAIN, "ACCUMULATION_STEPS", 1))
    if accumulation_steps < 1:
        raise ValueError("TRAIN.ACCUMULATION_STEPS must be at least 1")
    gradient_cache_enabled = bool(
        getattr(cfg.TRAIN, "GRADIENT_CACHE_SOFTCON", False)
    )
    if gradient_cache_enabled:
        if int(cfg.TRAIN.BATCH_SIZE) != 1:
            raise ValueError("Gradient-cached SoftCon currently requires TRAIN.BATCH_SIZE=1")
        if not cfg.FG_ALIGN.ENABLED:
            raise ValueError("Gradient-cached path is reserved for the FGAlign experiment")

        train_iterator = iter(train_dataloader)
        progress = tqdm(total=len(train_dataloader))
        while True:
            batch_group = []
            for _ in range(accumulation_steps):
                try:
                    batch_group.append(next(train_iterator))
                except StopIteration:
                    break
            if not batch_group:
                break

            cpu_rng_states = []
            cuda_rng_states = []
            cached_patches = []
            cached_texts = []
            prototype_state = None
            if getattr(model, "prototype_bank", None) is not None:
                prototype_state = copy.deepcopy(model.prototype_bank.state_dict())
            with torch.no_grad():
                for batch in batch_group:
                    cpu_rng_states.append(torch.get_rng_state())
                    cuda_rng_states.append(torch.cuda.get_rng_state())
                    patch_mean, text_features = model(
                        image=batch["image"].to(cfg.MODEL.DEVICE),
                        text=batch["text_prompt"],
                        foreground_mask=batch["ground_truth_mask"].to(cfg.MODEL.DEVICE),
                        return_contrastive_features_only=True,
                    )
                    cached_patches.append(patch_mean.detach())
                    cached_texts.append(text_features.detach())
            post_cache_cpu_rng = torch.get_rng_state()
            post_cache_cuda_rng = torch.cuda.get_rng_state()
            patch_bank = torch.cat(cached_patches, dim=0)
            text_bank = torch.cat(cached_texts, dim=0)
            # Replay the exact same EMA trajectory during the differentiable
            # pass so cached and recomputed features remain identical.
            if prototype_state is not None:
                model.prototype_bank.load_state_dict(prototype_state)

            optimizer.zero_grad()
            offset = 0
            group_size = len(batch_group)
            for batch, cpu_state, cuda_state in zip(
                batch_group, cpu_rng_states, cuda_rng_states
            ):
                torch.set_rng_state(cpu_state)
                torch.cuda.set_rng_state(cuda_state)
                images = batch["image"].to(cfg.MODEL.DEVICE)
                masks = batch['ground_truth_mask'].to(cfg.MODEL.DEVICE)
                (
                    seg_logits,
                    _,
                    fg_align_loss,
                    patch_mean,
                    text_features,
                ) = model(
                    image=images,
                    text=batch["text_prompt"],
                    foreground_mask=masks,
                    compute_clip=False,
                    return_contrastive_features=True,
                )
                microbatch_size = patch_mean.shape[0]
                expected_patch = patch_bank[offset:offset + microbatch_size]
                expected_text = text_bank[offset:offset + microbatch_size]
                if not torch.allclose(patch_mean.detach(), expected_patch, atol=1e-5, rtol=1e-4):
                    raise RuntimeError("Gradient-cache visual features changed between passes")
                if not torch.allclose(text_features.detach(), expected_text, atol=1e-5, rtol=1e-4):
                    raise RuntimeError("Gradient-cache text features changed between passes")
                clip_loss = cached_soft_contrastive_loss(
                    patch_mean,
                    text_features,
                    patch_bank,
                    text_bank,
                    offset,
                    float(model.temperature),
                )
                seg_loss = calc_loss(seg_logits, masks, ce_loss, dice_loss, cfg)
                mail_reg_loss = model.mail_identity_regularization()
                loss = (
                    seg_loss
                    + cfg.TRAIN.CLIP_WEIGHT * clip_loss
                    + fg_align_weight * fg_align_loss
                    + mail_reg_weight * mail_reg_loss
                )
                backward_loss = (
                    (seg_loss + fg_align_weight * fg_align_loss
                     + mail_reg_weight * mail_reg_loss) / group_size
                    + cfg.TRAIN.CLIP_WEIGHT * clip_loss
                )
                if getattr(model, "last_anchor_drift", None) is not None:
                    epoch_anchor_drifts.append(model.last_anchor_drift)
                if (
                    bool(cfg.FG_ALIGN.get("ANCHOR_DIAGNOSTICS", False))
                    and (epoch + 1) in anchor_gradient_diagnostic_epochs
                    and not anchor_gradient_diagnostic_done
                    and getattr(model, "last_anchor_loss", None) is not None
                ):
                    seg_gradient = torch.autograd.grad(
                        seg_loss, text_features, retain_graph=True, allow_unused=True
                    )[0]
                    anchor_gradient = torch.autograd.grad(
                        model.last_anchor_loss,
                        text_features,
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                    if seg_gradient is not None and anchor_gradient is not None:
                        seg_flat = seg_gradient.reshape(-1)
                        anchor_flat = anchor_gradient.reshape(-1)
                        if bool(seg_flat.norm() > 0) and bool(anchor_flat.norm() > 0):
                            epoch_anchor_grad_cosines.append(
                                float(torch.nn.functional.cosine_similarity(
                                    seg_flat, anchor_flat, dim=0
                                ).detach().cpu())
                            )
                    anchor_gradient_diagnostic_done = True
                backward_loss.backward()
                offset += microbatch_size
                epoch_losses.append(loss.item())
                epoch_seg_losses.append(seg_loss.item())
                epoch_clip_losses.append(clip_loss.item())
                epoch_fg_align_losses.append(fg_align_loss.item())
                epoch_mail_reg_losses.append(mail_reg_loss.item())
                progress.update(1)

            torch.set_rng_state(post_cache_cpu_rng)
            torch.cuda.set_rng_state(post_cache_cuda_rng)
            optimizer.step()
        progress.close()
    else:
        optimizer.zero_grad()
        for i, batch in enumerate(tqdm(train_dataloader)):
            images = batch["image"].to(cfg.MODEL.DEVICE)
            masks = batch['ground_truth_mask'].to(cfg.MODEL.DEVICE)
            model_outputs = model(
                image=images,
                text=batch["text_prompt"],
                foreground_mask=masks if cfg.FG_ALIGN.ENABLED else None,
            )
            if cfg.FG_ALIGN.ENABLED:
                seg_logits, clip_loss, fg_align_loss = model_outputs
            else:
                seg_logits, clip_loss = model_outputs
                fg_align_loss = seg_logits.sum() * 0.0
            seg_loss = calc_loss(seg_logits, masks, ce_loss, dice_loss, cfg)
            mail_reg_loss = model.mail_identity_regularization()
            loss = (
                seg_loss
                + cfg.TRAIN.CLIP_WEIGHT * clip_loss
                + fg_align_weight * fg_align_loss
                + mail_reg_weight * mail_reg_loss
            )
            accumulation_group_start = (i // accumulation_steps) * accumulation_steps
            accumulation_group_size = min(
                accumulation_steps,
                len(train_dataloader) - accumulation_group_start,
            )
            (loss / accumulation_group_size).backward()
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_dataloader):
                optimizer.step()
                optimizer.zero_grad()
            epoch_losses.append(loss.item())
            epoch_seg_losses.append(seg_loss.item())
            epoch_clip_losses.append(clip_loss.item())
            epoch_fg_align_losses.append(fg_align_loss.item())
            epoch_mail_reg_losses.append(mail_reg_loss.item())
            if getattr(model, "last_anchor_drift", None) is not None:
                epoch_anchor_drifts.append(model.last_anchor_drift)

    # Scheduler step at the end of the epoch
    scheduler.step()

    # End of epoch operations
    mean_epoch_loss = mean(epoch_losses)
    mean_seg_loss = mean(epoch_seg_losses)
    mean_clip_loss = mean(epoch_clip_losses)
    mean_fg_align_loss = mean(epoch_fg_align_losses)
    mean_mail_reg_loss = mean(epoch_mail_reg_losses)
    mean_anchor_drift = (
        mean(epoch_anchor_drifts) if epoch_anchor_drifts else float("nan")
    )
    mean_anchor_grad_cosine = (
        mean(epoch_anchor_grad_cosines)
        if epoch_anchor_grad_cosines else float("nan")
    )
    anchor_effective_weight = (
        float(model.current_anchor_weight().detach().cpu())
        if hasattr(model, "current_anchor_weight")
        else 0.0
    )
    # Validation phase
    mean_val_loss, mean_val_dice = evaluate_validation_loss(model, val_dataloader, cfg.MODEL.DEVICE)
    logger.info(
        f'EPOCH: {epoch+1} | Training Loss: {mean_epoch_loss:.4f} '
        f'| Seg: {mean_seg_loss:.4f} | CLIP: {mean_clip_loss:.4f} '
        f'| FGAlign: {mean_fg_align_loss:.4f} (weight={fg_align_weight:.6f}) '
        f'| MAILReg: {mean_mail_reg_loss:.6f} (weight={mail_reg_weight:.6f}) '
        f'| MAILStrength: {mail_strength:.6f} '
        f'| PrototypeStrength: {prototype_strength:.6f} '
        f'| AnchorBase: {anchor_base_weight:.6f} '
        f'| AnchorEffective: {anchor_effective_weight:.6f} '
        f'| AnchorDrift: {mean_anchor_drift:.6f} '
        f'| AnchorGradCos: {mean_anchor_grad_cosine:.6f} '
        f'| Validation Loss: {mean_val_loss:.4f}'
    )

    # Save the best model based on validation loss
    if mean_val_dice > best_dice:
        logger.info(f"New best Dice: {best_dice:.4f} → {mean_val_dice:.4f}")
        best_dice = mean_val_dice
        if bool(getattr(cfg.TRAIN, "SAVE_BEST", True)):
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_dice": best_dice,
            }, os.path.join(
                cfg.output_dir,
                cfg.DATASET.NAME,
                "trained_models",
                f"seed{cfg.seed}",
                f"{results_name}_best_dice.pth"
            ))
    else:
        logger.info(f"Dice: {mean_val_dice:.4f}")

    # Save the latest model
    torch.save({
        "model": model.state_dict(),
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_loss": best_loss
    }, 
    os.path.join(
    cfg.output_dir,
    cfg.DATASET.NAME,
    "trained_models",
    f"seed{cfg.seed}",
    f"{results_name}_latest.pth")
    )
