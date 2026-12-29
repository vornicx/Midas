# Install Midas without a terminal

| | |
|---|---|
| **Windows** 10 or 11, 64 bits | [**Midas-Setup.exe**](https://github.com/vornicx/Midas/releases/latest/download/Midas-Setup.exe) |
| **macOS** 13 or later, Apple silicon or Intel | [**Midas.dmg**](https://github.com/vornicx/Midas/releases/latest/download/Midas.dmg) |

They install only for your user, ask for no administrator password and download about 200 MB. When they finish, Midas opens,
shows the agents it found and connects them with one button. From then on it is among your programs, like any other.

## The warning you will see the first time

These installers are not signed with a paid certificate yet, so Windows and macOS do not know who made them and say so.

**Windows** may show *"Windows protected your PC"*: click **More info**, then **Run anyway**.

**macOS** says that it cannot check *Install Midas*:

1. Click **Done** (not *Move to Bin*).
2. Open **System Settings → Privacy & Security** and scroll down to the line about *Install Midas*.
3. Click **Open Anyway** and confirm with your password or Touch ID.

To check where a file comes from: they are built by [this public workflow](../.github/workflows/installers.yml), which also
installs, uses and removes Midas on real Windows and Mac machines before a release can include them. If you would rather not
open them, the [commands](../README.md#connect-it-to-your-coding-agent) install exactly the same.

## Update

Midas tells you in its home page, with a button. `midas update` does the same, and so does opening a newer installer.

## Remove

- **Windows**: Settings → Apps → Installed apps → Midas → Uninstall.
- **macOS**: open *Install Midas* again and choose **Uninstall**.

Your agents stop using Midas. **Your memories stay** in the `.midas` folder of your user, in case you come back; delete that
folder to erase them.

## If it does not work

- *"Could not be installed"*: it needs the internet while it installs. On a Mac the details are in `~/.midas/install.log`.
- In Windows, close the agents that use Midas before uninstalling it: an open program cannot be deleted.
- Anything else: [open an issue](https://github.com/vornicx/Midas/issues).
