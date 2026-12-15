import os
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.optim as optim
import torchvision.utils as vutils
import matplotlib.pyplot as plt


# специальная функция инициализации весов из оригинальной статьи DCGAN.
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    def __init__(self, z_dim=100, channels_img=3, features_g=64):
        super().__init__()
        # на входе вектор шума размера (batch_size, z_dim, 1, 1)
        self.net = nn.Sequential(
            # (z_dim, 1, 1) -> (512, 4, 4)
            self._block(z_dim, features_g * 8, kernel_size=4, stride=1, padding=0),
            # (512, 4, 4) -> (256, 8, 8)
            self._block(features_g * 8, features_g * 4, kernel_size=4, stride=2, padding=1),
            # (256, 8, 8) -> (128, 16, 16)
            self._block(features_g * 4, features_g * 2, kernel_size=4, stride=2, padding=1),
            # (128, 16, 16) -> (64, 32, 32)
            self._block(features_g * 2, features_g, kernel_size=4, stride=2, padding=1),
            # (64, 32, 32) -> (3, 64, 64)
            nn.ConvTranspose2d(
                features_g, channels_img, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.Tanh(),  # пиксели [-1, 1]
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, channels_img=3, features_d=64):
        super().__init__()
        # на входе картинка размера (batch_size, 3, 64, 64)
        self.net = nn.Sequential(
            # (3, 64, 64) -> (64, 32, 32)
            # в первом слое дискриминатора не использовать BatchNorm, чтобы не испортить цвета
            nn.Conv2d(
                channels_img, features_d, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),
            # (64, 32, 32) -> (128, 16, 16)
            self._block(features_d, features_d * 2, kernel_size=4, stride=2, padding=1),
            # (128, 16, 16) -> (256, 8, 8)
            self._block(features_d * 2, features_d * 4, kernel_size=4, stride=2, padding=1),
            # (256, 8, 8) -> (512, 4, 4)
            self._block(features_d * 4, features_d * 8, kernel_size=4, stride=2, padding=1),
            # (512, 4, 4) -> (1, 1, 1)
            nn.Conv2d(features_d * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),  # вероятность от 0 (фейк) до 1 (оригинал)
        )

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CelebADataset(Dataset):
    def __init__(self, root_dir, img_size=64):
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [
            f for f in os.listdir(root_dir)
            if f.lower().endswith(valid_extensions)
        ]

        # обрезка и ресайз, формат uint8
        prep = transforms.Compose([
            transforms.CenterCrop(178),
            transforms.Resize((img_size, img_size)),
            transforms.PILToTensor()
        ])

        print(f"Загрузка {len(image_files)} фото в RAM")
        self.images = []
        for f in image_files:
            img_path = os.path.join(root_dir, f)
            with Image.open(img_path) as img:
                self.images.append(prep(img.convert("RGB")))
        print("Датасет успешно загружен в RAM!")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return (self.images[idx].float() / 127.5) - 1.0


DATA_PATH = r"C:\img_align_celeba"
OUTPUT_DIR = "gan_results"

BATCH_SIZE = 128
IMG_SIZE = 64
CHANNELS_IMG = 3
Z_DIM = 100
NUM_EPOCHS = 25
LEARNING_RATE = 0.0002
BETA1 = 0.5

os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/checkpoints", exist_ok=True)


def save_loss_plot(g_losses, d_losses, save_path):
    plt.figure(figsize=(10, 5))
    plt.title("График функций потерь Генератора и Дискриминатора (DCGAN)")
    plt.plot(g_losses, label="Generator Loss (G)")
    plt.plot(d_losses, label="Discriminator Loss (D)")
    plt.xlabel("Итерации (батчи)")
    plt.ylabel("Loss (BCELoss)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.close()


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение запущено на устройстве: {device}")

    dataset = CelebADataset(DATA_PATH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    gen = Generator(z_dim=Z_DIM, channels_img=CHANNELS_IMG).to(device)
    disc = Discriminator(channels_img=CHANNELS_IMG).to(device)
    gen.apply(weights_init)
    disc.apply(weights_init)

    criterion = nn.BCELoss()
    opt_gen = optim.Adam(gen.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
    opt_disc = optim.Adam(disc.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))

    # фиксированный шум из 64 векторов для прогона после каждой эпохи для отслеживания прогресса
    fixed_noise = torch.randn(64, Z_DIM, 1, 1, device=device)

    # Списки для записи истории ошибок
    G_losses = []
    D_losses = []

    print("Начинаем обучение...")
    for epoch in range(NUM_EPOCHS):
        for batch_idx, real_imgs in enumerate(dataloader):
            real_imgs = real_imgs.to(device)
            cur_batch_size = real_imgs.shape[0]

            # обучаем дискриминатор
            disc.zero_grad()

            # прогоняем настоящие фото метка = 0,9 label smoothing
            label_real = torch.full((cur_batch_size,), 0.9, dtype=torch.float, device=device)
            output_real = disc(real_imgs).view(-1)
            loss_disc_real = criterion(output_real, label_real)
            loss_disc_real.backward()

            # генерируем фейки и прогоняем через дискриминатор
            noise = torch.randn(cur_batch_size, Z_DIM, 1, 1, device=device)
            fake_imgs = gen(noise)
            label_fake = torch.zeros(cur_batch_size, dtype=torch.float, device=device)

            # .detach() отрезает градиенты от генератора, чтобы на этом шаге не тратить память и не обновлять его веса
            output_fake = disc(fake_imgs.detach()).view(-1)
            loss_disc_fake = criterion(output_fake, label_fake)
            loss_disc_fake.backward()

            loss_disc = loss_disc_real + loss_disc_fake
            opt_disc.step()

            # обучаем генератор
            gen.zero_grad()

            #  прогоняем сгенерированные картинки через обновленный дискриминатор, но метка 1
            label_gen = torch.ones(cur_batch_size, dtype=torch.float, device=device)
            output_gen = disc(fake_imgs).view(-1)
            loss_gen = criterion(output_gen, label_gen)
            loss_gen.backward()

            # обновляем веса Генератора
            opt_gen.step()

            # графики обучения
            G_losses.append(loss_gen.item())
            D_losses.append(loss_disc.item())
            if batch_idx % 200 == 0:
                print(
                    f"Эпоха [{epoch + 1}/{NUM_EPOCHS}] "
                    f"Батч [{batch_idx}/{len(dataloader)}] | "
                    f"Loss D: {loss_disc.item():.4f} | Loss G: {loss_gen.item():.4f}"
                )

        # сохраняем сетку картинок и чекпоинт
        with torch.no_grad():
            fake_sample = gen(fixed_noise).detach().cpu()
            vutils.save_image(
                fake_sample,
                f"{OUTPUT_DIR}/images/epoch_{epoch + 1:02d}.png",
                normalize=True,
                nrow=8
            )

        # сохраняем веса моделей каждые 5 эпох (и на самой последней)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == NUM_EPOCHS:
            torch.save(gen.state_dict(), f"{OUTPUT_DIR}/checkpoints/gen_epoch_{epoch + 1}.pth")
            torch.save(disc.state_dict(), f"{OUTPUT_DIR}/checkpoints/disc_epoch_{epoch + 1}.pth")

        save_loss_plot(G_losses, D_losses, f"{OUTPUT_DIR}/loss_chart.png")

    print("Обучение успешно завершено! Результаты сохранены в папку:", OUTPUT_DIR)


if __name__ == "__main__":
    train()
