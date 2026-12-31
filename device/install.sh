#!/bin/sh
# Installs the Zelta device service on an Orange Pi running Debian, Ubuntu or Armbian.
# Run it as your normal user from this folder:  sh install.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
user=$(id -un)

sudo apt-get update
sudo apt-get install -y python3-opencv openssl
sudo usermod -aG video "$user"

sudo tee /etc/systemd/system/zelta-device.service >/dev/null <<UNIT
[Unit]
Description=Zelta child device
After=network.target

[Service]
User=$user
SupplementaryGroups=video
ExecStart=/usr/bin/python3 "$here/zelta_device.py"
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
UNIT

echo
echo "Pairing code for the phone app:"
python3 "$here/zelta_device.py" --show-code
sudo systemctl daemon-reload
sudo systemctl enable zelta-device
sudo systemctl restart zelta-device
echo "Installed. Watch it with:  journalctl -u zelta-device -f"
