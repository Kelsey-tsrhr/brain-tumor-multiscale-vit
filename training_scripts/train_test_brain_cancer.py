import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import (
	ConvNeXt_Tiny_Weights,
	DenseNet121_Weights,
	DenseNet169_Weights,
	EfficientNet_B0_Weights,
	MobileNet_V3_Large_Weights,
	VGG16_Weights,
	VGG19_Weights,
	ViT_B_16_Weights,
	convnext_tiny,
	densenet121,
	densenet169,
	efficientnet_b0,
	mobilenet_v3_large,
	vgg16,
	vgg19,
	vit_b_16,
)


def set_seed(seed: int) -> None:
	random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def split_train_val_indices(samples, val_ratio: float, seed: int):
	if not 0.0 < val_ratio < 1.0:
		raise ValueError("val_ratio must be between 0 and 1")

	grouped = defaultdict(list)
	for idx, (_, class_id) in enumerate(samples):
		grouped[class_id].append(idx)

	rng = random.Random(seed)
	train_indices, val_indices = [], []

	for class_id in sorted(grouped.keys()):
		indices = grouped[class_id]
		rng.shuffle(indices)
		n = len(indices)

		n_val = max(1, int(n * val_ratio))
		n_val = min(n_val, n - 1)
		n_train = n - n_val

		train_indices.extend(indices[:n_train])
		val_indices.extend(indices[n_train : n_train + n_val])

	return train_indices, val_indices


def build_dataloaders(
	data_dir: Path,
	image_size: int,
	batch_size: int,
	num_workers: int,
	val_ratio: float,
	seed: int,
):
	train_dir = data_dir / "Training"
	test_dir = data_dir / "Testing"
	if not train_dir.is_dir() or not test_dir.is_dir():
		raise FileNotFoundError(
			f"Expected Training/ and Testing/ under dataset root: {data_dir}"
		)

	base_dataset = ImageFolder(str(train_dir))
	test_base_dataset = ImageFolder(str(test_dir))
	if base_dataset.class_to_idx != test_base_dataset.class_to_idx:
		raise ValueError("Training and Testing class folders do not match")

	train_idx, val_idx = split_train_val_indices(base_dataset.samples, val_ratio, seed)

	train_transform = transforms.Compose(
		[
			transforms.Resize((image_size, image_size)),
			transforms.RandomHorizontalFlip(),
			transforms.RandomRotation(10),
			transforms.ToTensor(),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		]
	)
	eval_transform = transforms.Compose(
		[
			transforms.Resize((image_size, image_size)),
			transforms.ToTensor(),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		]
	)

	train_dataset = Subset(ImageFolder(str(train_dir), transform=train_transform), train_idx)
	val_dataset = Subset(ImageFolder(str(train_dir), transform=eval_transform), val_idx)
	test_dataset = ImageFolder(str(test_dir), transform=eval_transform)

	train_loader = DataLoader(
		train_dataset,
		batch_size=batch_size,
		shuffle=True,
		num_workers=num_workers,
		pin_memory=True,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=True,
	)
	test_loader = DataLoader(
		test_dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=True,
	)

	return train_loader, val_loader, test_loader, base_dataset.classes


def build_model(
	backbone: str,
	num_classes: int,
	pretrained: bool,
) -> nn.Module:
	if backbone == "vit_b_16":
		weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
		model = vit_b_16(weights=weights)
		in_features = model.heads.head.in_features
		model.heads.head = nn.Linear(in_features, num_classes)
		return model

	if backbone == "vgg16":
		weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
		model = vgg16(weights=weights)
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		return model

	if backbone == "vgg19":
		weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
		model = vgg19(weights=weights)
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		return model

	if backbone == "densenet121":
		weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
		model = densenet121(weights=weights)
		in_features = model.classifier.in_features
		model.classifier = nn.Linear(in_features, num_classes)
		return model

	if backbone == "densenet169":
		weights = DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None
		model = densenet169(weights=weights)
		in_features = model.classifier.in_features
		model.classifier = nn.Linear(in_features, num_classes)
		return model

	if backbone == "efficientnet_b0":
		weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
		model = efficientnet_b0(weights=weights)
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		return model

	if backbone == "mobilenet_v3_large":
		weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
		model = mobilenet_v3_large(weights=weights)
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		return model

	if backbone == "convnext_tiny":
		weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
		model = convnext_tiny(weights=weights)
		in_features = model.classifier[-1].in_features
		model.classifier[-1] = nn.Linear(in_features, num_classes)
		return model

	raise ValueError(f"Unsupported backbone: {backbone}")


def run_one_epoch(model, dataloader, criterion, optimizer, device, train: bool):
	if train:
		model.train()
	else:
		model.eval()

	total_loss = 0.0
	total_correct = 0
	total_samples = 0

	with torch.set_grad_enabled(train):
		for images, labels in dataloader:
			images = images.to(device, non_blocking=True)
			labels = labels.to(device, non_blocking=True)

			if train:
				optimizer.zero_grad(set_to_none=True)

			logits = model(images)
			loss = criterion(logits, labels)

			if train:
				loss.backward()
				optimizer.step()

			preds = torch.argmax(logits, dim=1)
			total_correct += (preds == labels).sum().item()
			total_loss += loss.item() * labels.size(0)
			total_samples += labels.size(0)

	avg_loss = total_loss / total_samples
	avg_acc = total_correct / total_samples
	return avg_loss, avg_acc


def parse_args():
	parser = argparse.ArgumentParser(description="Train and test image classification backbones on Brain_Cancer dataset")
	parser.add_argument("--data_dir", type=str, default=str(Path(__file__).resolve().parent / "data"))
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--weight_decay", type=float, default=1e-4)
	parser.add_argument("--img_size", type=int, default=224)
	parser.add_argument("--num_workers", type=int, default=4)
	parser.add_argument("--val_ratio", type=float, default=0.2, help="Fraction of Training used for validation")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument(
		"--backbone",
		type=str,
		default="vit_b_16",
		choices=[
			"vit_b_16",
			"vgg16",
			"vgg19",
			"densenet121",
			"densenet169",
			"efficientnet_b0",
			"mobilenet_v3_large",
			"convnext_tiny",
		],
		help="Backbone architecture to train.",
	)

	parser.add_argument("--save_path", type=str, default=None)

	parser.add_argument(
		"--scratch",
		action="store_true",
		default= True,
		help="Train from scratch instead of using ImageNet pretrained weights",
	)
	return parser.parse_args()


def default_save_path(backbone: str) -> Path:
	if backbone == "vit_b_16":
		return Path("best_vit_brain_cancer.pth")
	return Path(f"best_{backbone}_brain_cancer.pth")


def main():
	args = parse_args()
	set_seed(args.seed)

	data_dir = Path(args.data_dir)
	if not data_dir.exists():
		raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")

	train_loader, val_loader, test_loader, class_names = build_dataloaders(
		data_dir=data_dir,
		image_size=args.img_size,
		batch_size=args.batch_size,
		num_workers=args.num_workers,
		val_ratio=args.val_ratio,
		seed=args.seed,
	)

	print(f"Classes ({len(class_names)}): {class_names}")
	print(
		"Split sizes - "
		f"train: {len(train_loader.dataset)}, "
		f"val: {len(val_loader.dataset)}, "
		f"test: {len(test_loader.dataset)}"
	)

	print(f"Backbone: {args.backbone}")
	model = build_model(
		backbone=args.backbone,
		num_classes=len(class_names),
		pretrained=not args.scratch,
	).to(device)

	criterion = nn.CrossEntropyLoss()
	optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
	scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

	best_val_acc = 0.0
	save_path = Path(args.save_path) if args.save_path else default_save_path(args.backbone)

	for epoch in range(1, args.epochs + 1):
		train_loss, train_acc = run_one_epoch(
			model, train_loader, criterion, optimizer, device, train=True
		)
		val_loss, val_acc = run_one_epoch(
			model, val_loader, criterion, optimizer, device, train=False
		)
		scheduler.step()

		print(
			f"Epoch [{epoch}/{args.epochs}] "
			f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
			f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
		)

		if val_acc > best_val_acc:
			best_val_acc = val_acc
			torch.save(
				{
					"model_state_dict": model.state_dict(),
					"class_names": class_names,
					"args": vars(args),
					"best_val_acc": best_val_acc,
				},
				save_path,
			)
			print(f"Saved best model to {save_path} (val_acc={best_val_acc:.4f})")

	if save_path.exists():
		checkpoint = torch.load(save_path, map_location=device)
		model.load_state_dict(checkpoint["model_state_dict"])
		print(f"Loaded best model from {save_path} for final test.")

	test_loss, test_acc = run_one_epoch(
		model, test_loader, criterion, optimizer, device, train=False
	)
	print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")


if __name__ == "__main__":
	main()
