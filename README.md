# TableRunner

I started this project on December 10, 2026
TableRunner is a robot which can drive around on a table and detect when it it about to fall off the table, and then move away from the edge.

# Components

* Raspberry Pi 4b
* L293D Dual H-Bridge Motor Driver
* 9V Battery
* 2 Gearbox Motors
* 2 Wheels
* Swivel Wheel
* Logitech C930E Business Webcam (I used this but you can use any other camera which is compatible with cv2)
* Jumper wires
* Breadboard
* Robot Chassis

# Wiring

> *BCM is the GPIO pin number, not the physical pin number*

| L293D Pin | Function | Connects To |
| :--- | :--- | :--- |
| **1** | EN1,2 (Left PWM) | Pi **BCM 18** (physical 12) |
| **2** | IN1 | Pi **BCM 17** (physical 11) |
| **3** | OUT1 | Left DC motor terminal A |
| **4, 5, 12, 13** | GND | Common GND (Pi GND + 9V battery `-`) |
| **6** | OUT2 | Left DC motor terminal B |
| **7** | IN2 | Pi **BCM 27** (physical 13) |
| **8** | VCC2 (Motor power) | 9V battery `+` |
| **9** | EN3,4 (Right PWM) | Pi **BCM 25** (physical 22) |
| **10** | IN3 | Pi **BCM 22** (physical 15) |
| **11** | OUT3 | Right DC motor terminal A |
| **14** | OUT4 | Right DC motor terminal B |
| **15** | IN4 | Pi **BCM 23** (physical 16) |
| **16** | VCC1 (Logic power) | Pi **5V** (physical 2 or 4) |

> **Power notes:** Tie all four L293D grounds (`4, 5, 12, 13`), Pi `GND`, and the 9V battery `-` together.