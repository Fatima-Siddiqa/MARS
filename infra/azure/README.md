# Deploying MARS on an Azure VM (owner: Mariam)

One Ubuntu VM runs the whole system with Docker Compose:

| Service | What it runs |
|---|---|
| `frontend` | Next.js dashboard |
| `backend` | FastAPI, with the Technical, Sentiment, Fundamentals, FX and Forensics agents |
| `macro` | Macroeconomic agent service, with its nightly refresh |
| `caddy` | Reverse proxy with automatic HTTPS: `/` goes to the dashboard, `/api` to the backend |

The code comes from GitHub (`dev`, which holds all three members' merged work). The data is not in git, so it is uploaded once as a bundle.

## 1. Azure account (once)

Sign up at <https://azure.microsoft.com/free/students> with the university e-mail. This gives USD 100 of credit and needs no card.

## 2. Create the VM (Azure portal → Virtual machines → Create)

| Setting | Value |
|---|---|
| Image | Ubuntu Server 24.04 LTS |
| Size | **B2s** (2 vCPU, 4 GB): about USD 1 a day, so **stop the VM when not in use** |
| Authentication | SSH public key, user name `mars`; download the `.pem` key |
| Inbound ports | SSH (22), HTTP (80), HTTPS (443) |
| Disk | 30 GB Standard SSD |

After it is created: VM → Overview → **DNS name → Configure** → enter a label such as `mars-fyp`. The address becomes `mars-fyp.<region>.cloudapp.azure.com`.

## 3. Upload the data (from the laptop, PowerShell)

```powershell
python infra/azure/pack_data.py C:/MARS/MARS C:/MARS/mars_data.tar.gz
scp -i path\to\key.pem C:\MARS\mars_data.tar.gz mars@<dns-name>:~
scp -i path\to\key.pem infra\azure\setup_vm.sh mars@<dns-name>:~
```

## 4. Install and start (on the VM)

```bash
ssh -i path/to/key.pem mars@<dns-name>
bash setup_vm.sh <dns-name> dev ~/mars_data.tar.gz
```

The first run builds the images, which takes about 10–15 minutes. Then open `https://<dns-name>`.

## Day to day

| Task | Command or action |
|---|---|
| Update to the latest `dev` | `bash setup_vm.sh <dns-name> dev` |
| Logs | `cd /srv/mars/code/infra/azure && sudo docker compose logs -f backend` |
| New data | rerun `pack_data.py`, copy the bundle, rerun `setup_vm.sh` with it |
| Save credit | Azure portal → VM → **Stop**. Start it again before the demo; the address stays the same. |

## Run on a laptop (demo, Windows with Docker Desktop)

The same stack runs on a laptop, for example for a demonstration without a cloud account.

1. Unpack the data bundle into a folder, for example `C:\MARS\mars-local`. You get `data\` and `macro-data\`.
2. From `infra/azure` in Git Bash, run:

   ```bash
   MARS_DOMAIN=:80 MARS_DATA_DIR=C:/MARS/mars-local/data MARS_MACRO_DATA_DIR=C:/MARS/mars-local/macro-data \
     docker compose -p mars up -d --build
   ```

3. Open `http://localhost`. Others on the same Wi-Fi can open `http://<laptop IP>`.

With `MARS_DOMAIN=:80`, Caddy serves plain HTTP on every address. This avoids certificate warnings on a projector.

To stop: `docker compose -p mars down`. The data stays in the bundle folder.

## Notes

- There is no login yet (FYP-2 work). Share the address only with the panel and supervisor.
- The raw data stays on the VM. Only agent results are served, and no data files are exposed.
