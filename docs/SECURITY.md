# Security

## 1. Scope

The engine runs on the user's own Mac, started by the app under the same account. It protects the user from a bad model file and from a changed download. It does not protect against software that already runs as the user.

## 2. Controls

- **Pinned download.** Each app version holds the link, size and SHA-256 of one archive. The app checks them before it unpacks anything.
- **Locked packages.** Every package has a hash in `requirements/`, and the two built from source have a commit. The build fails when one differs.
- **No network.** The worker opens no port and downloads nothing. The Hugging Face libraries run in offline mode, with telemetry off.
- **No secrets.** The app starts it with a clean environment and never sends a key or token.
- **No pickle.** PyTorch is not in the archive, so files that can run code when opened cannot be loaded. Models and LoRAs are safetensors.
- **Isolated Python.** `-I` ignores the user's Python settings, paths and packages.

## 3. Known limits

- The archive is not signed or notarized. Its trust comes from the hash in the app.
- The libraries that read pictures, video and sound handle files the user picked. A flaw in one of them runs with the rights of the user.
- Whoever can publish a release here cannot change an engine that is already pinned, because the hash would not match. A new pin goes through a pull request in the app.

## 4. Reporting

Open a private report under **Security** in this repo. Please do not put details in a public issue.
