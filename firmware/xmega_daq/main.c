/*
 * LeJEPA-Signals — Phase 4 Reference Bare-Metal DAQ Firmware
 * Target: ATxmega256A3BU (XMEGA-A3BU Xplained)
 * Compiler: Microchip XC8 (xc8-cc -mcpu=ATxmega256A3BU) or avr-gcc
 *
 * Pinout (XMEGA-A3BU Xplained, Stage 4A — zero extra components):
 *   PE4  : LCD backlight PWM excitation (TCE1.CCA, 0..255 @ ~15.6 kHz)
 *   PA0  : Onboard TEMT6000 ambient light sensor (ADCA CH0)
 *   PA1  : Onboard NTC thermistor voltage divider (ADCA CH0)
 *   PA2  : Auxiliary / RC filter / QTouch pin (ADCA CH0)
 *   PA3..PA5 : Floating / header ADC channels (real hardware noise distractors)
 *   PR0  : Status LED (toggles on each completed DAQ frame)
 *
 * Wire Protocol (ASCII, 115200 8N1 or USB CDC via ASF udi_cdc_* hooks):
 *   Host -> MCU:
 *     "U <0..255>\n" : Update PE4 PWM duty and immediately return 6-ch ADC frame
 *     "R\n" / "?\n"  : Sample all 6 ADC channels and return current frame
 *   MCU -> Host:
 *     "Y <u>,<pa0>,<pa1>,<pa2>,<pa3>,<pa4>,<pa5>\n"
 */

#define F_CPU 32000000UL

#include <avr/io.h>
#include <stdint.h>
#include <stdlib.h>

#define DAQ_NUM_CHANNELS 6
#define ADC_OVERSAMPLE   4

/* --- Transport abstraction (USARTC0 by default; swap for ASF udi_cdc_* on USB) --- */
#ifndef USE_ASF_USB_CDC

static void transport_init(void) {
    /* PC3 = TXD0 (output), PC2 = RXD0 (input) */
    PORTC.OUTSET = PIN3_bm;
    PORTC.DIRSET = PIN3_bm;
    PORTC.DIRCLR = PIN2_bm;

    /* 115200 baud @ 32 MHz: BSEL = 131, BSCALE = -3 (0.08% error) */
    USARTC0.BAUDCTRLA = 131;
    USARTC0.BAUDCTRLB = (uint8_t)((-3 << USART_BSCALE_gp) & 0xF0);
    USARTC0.CTRLC = USART_CHSIZE_8BIT_gc | USART_PMODE_DISABLED_gc;
    USARTC0.CTRLB = USART_RXEN_bm | USART_TXEN_bm;
}

static void transport_putc(char c) {
    while (!(USARTC0.STATUS & USART_DREIF_bm)) {
    }
    USARTC0.DATA = (uint8_t)c;
}

static char transport_getc(void) {
    while (!(USARTC0.STATUS & USART_RXCIF_bm)) {
    }
    return (char)USARTC0.DATA;
}

#else
#include <udi_cdc.h>
static void transport_init(void) {}
static void transport_putc(char c) { udi_cdc_putc((int)c); }
static char transport_getc(void) { return (char)udi_cdc_getc(); }
#endif

static void transport_puts(const char *s) {
    while (*s) {
        transport_putc(*s++);
    }
}

static void transport_put_u16(uint16_t val) {
    char buf[6];
    uint8_t i = 0;
    if (val == 0) {
        transport_putc('0');
        return;
    }
    while (val > 0 && i < sizeof(buf)) {
        buf[i++] = (char)('0' + (val % 10));
        val /= 10;
    }
    while (i > 0) {
        transport_putc(buf[--i]);
    }
}

/* --- System Clock: 32 MHz Internal RC Oscillator --- */
static void clock_init_32mhz(void) {
    OSC.CTRL |= OSC_RC32MEN_bm;
    while (!(OSC.STATUS & OSC_RC32MRDY_bm)) {
    }
    CCP = CCP_IOREG_gc;
    CLK.CTRL = CLK_SCLKSEL_RC32M_gc;
}

/* --- PE4 Backlight PWM via TCE1.CCA (8-bit, ~15.6 kHz) --- */
static uint8_t g_pwm_duty = 0;

static void pwm_init(void) {
    PORTE.DIRSET = PIN4_bm;
    TCE1.PER = 255;
    TCE1.CCA = 0;
    TCE1.CTRLB = TC1_CCAEN_bm | TC_WGMODE_SS_gc;
    /* 32 MHz / 8 / 256 = 15.625 kHz PWM carrier */
    TCE1.CTRLA = TC_CLKSEL_DIV8_gc;
}

static void pwm_set(uint8_t duty) {
    g_pwm_duty = duty;
    TCE1.CCABUF = duty;
}

/* --- ADCA: 12-bit Unsigned Single-Ended, VCC/1.6 Reference --- */
static void adc_init(void) {
    PORTA.DIRCLR = 0x3F; /* PA0..PA5 inputs */
    ADCA.CTRLB = ADC_RESOLUTION_12BIT_gc;
    ADCA.REFCTRL = ADC_REFSEL_INTVCC_gc; /* VCC / 1.6 ~= 2.06 V */
    ADCA.PRESCALER = ADC_PRESCALER_DIV128_gc; /* 250 kHz ADC clock */
    ADCA.CH0.CTRL = ADC_CH_INPUTMODE_SINGLEENDED_gc;
    ADCA.CTRLA = ADC_ENABLE_bm;
}

static uint16_t adc_read_channel(uint8_t pin_idx) {
    static const uint8_t mux_lut[DAQ_NUM_CHANNELS] = {
        ADC_CH_MUXPOS_PIN0_gc,
        ADC_CH_MUXPOS_PIN1_gc,
        ADC_CH_MUXPOS_PIN2_gc,
        ADC_CH_MUXPOS_PIN3_gc,
        ADC_CH_MUXPOS_PIN4_gc,
        ADC_CH_MUXPOS_PIN5_gc,
    };

    ADCA.CH0.MUXCTRL = mux_lut[pin_idx];

    /* Discard first conversion after mux switch to allow S&H settling */
    ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
    ADCA.CH0.CTRL |= ADC_CH_START_bm;
    while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {
    }

    uint32_t acc = 0;
    for (uint8_t k = 0; k < ADC_OVERSAMPLE; ++k) {
        ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
        ADCA.CH0.CTRL |= ADC_CH_START_bm;
        while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {
        }
        acc += (uint16_t)ADCA.CH0.RES;
    }
    return (uint16_t)(acc / ADC_OVERSAMPLE);
}

static void send_daq_frame(void) {
    uint16_t samples[DAQ_NUM_CHANNELS];
    for (uint8_t ch = 0; ch < DAQ_NUM_CHANNELS; ++ch) {
        samples[ch] = adc_read_channel(ch);
    }

    transport_puts("Y ");
    transport_put_u16((uint16_t)g_pwm_duty);
    for (uint8_t ch = 0; ch < DAQ_NUM_CHANNELS; ++ch) {
        transport_putc(',');
        transport_put_u16(samples[ch]);
    }
    transport_putc('\n');
    PORTR.OUTTGL = PIN0_bm; /* Heartbeat LED on PR0 */
}

int main(void) {
    clock_init_32mhz();
    PORTR.DIRSET = PIN0_bm;
    pwm_init();
    adc_init();
    transport_init();

    char line[24];
    uint8_t pos = 0;

    for (;;) {
        char c = transport_getc();
        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            line[pos] = '\0';
            if (pos > 0) {
                if (line[0] == 'U' || line[0] == 'u') {
                    int val = atoi(&line[1]);
                    if (val < 0) {
                        val = 0;
                    } else if (val > 255) {
                        val = 255;
                    }
                    pwm_set((uint8_t)val);
                    send_daq_frame();
                } else if (line[0] == 'R' || line[0] == 'r' || line[0] == '?') {
                    send_daq_frame();
                }
            }
            pos = 0;
        } else if (pos < (uint8_t)(sizeof(line) - 1)) {
            line[pos++] = c;
        }
    }
}
