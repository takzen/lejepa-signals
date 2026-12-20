# ATxmega256A3BU Xplained DAQ Firmware (`firmware/xmega_daq`)

Minimal bare-metal C reference DAQ firmware for **Phase 4 (Stage 4A)** targeting the **ATxmega256A3BU Xplained** board with zero external components.

## Pinout (Stage 4A)
| Pin | Function | Role in LeJEPA-Signals |
| :--- | :--- | :--- |
| `PE4` | `TCE1.CCA` PWM (~15.6 kHz, `0..255`) | Known control action `u_t` (LCD backlight excitation) |
| `PA0` | Onboard TEMT6000 ambient light sensor | Primary coupled physical channel (`corr(u, PA0) ~ 0.99+`) |
| `PA1` | Onboard NTC thermistor | Slow thermal channel (finger-heat / warm-air anomaly test) |
| `PA2..PA5` | Auxiliary / floating ADC inputs | Real silicon noise & crosstalk distractor channels |
| `PR0` | Yellow status LED | Heartbeat toggle per DAQ frame |

## Wire Protocol
Compatible with both bare-metal USART (`115200 8N1`) and Atmel ASF USB CDC (`VID_03EB&PID_2404`, define `-DUSE_ASF_USB_CDC` when linking against ASF `udi_cdc`):

- `U <0..255>\n` -> sets `PE4` PWM duty, samples `PA0..PA5`, responds `Y u,c0,c1,c2,c3,c4,c5\n`
- `R\n` or `?\n` -> samples `PA0..PA5`, responds `Y u,c0,c1,c2,c3,c4,c5\n`

## Build & Flash (Windows + Microchip XC8 + `dfu-programmer`)
```powershell
# Compile .elf and .hex
.\firmware\xmega_daq\build.ps1

# Optional: flash over USB DFU (hold SW0 while plugging in USB to enter DFU bootloader)
.\firmware\xmega_daq\build.ps1 -Flash
```
