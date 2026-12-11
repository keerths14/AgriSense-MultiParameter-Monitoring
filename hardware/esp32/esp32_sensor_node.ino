/*
  ============================================================
        SMART PADDY FIELD MONITORING SYSTEM
        ESP32 - INTEGRATED SENSOR NODE
  ============================================================

  Sensors:
    1. Soil Moisture Sensor
    2. pH Sensor
    3. DS18B20 - Soil Temperature
    4. DHT11 - Room Temperature + Humidity
    5. BMP280 - Air Temperature + Pressure
    6. BH1750 / GY-302 - Light Intensity
    7. LM35 - Room Temperature (included, not used for analysis)

  ESP32 PIN CONFIGURATION
  ------------------------------------------------------------
    Soil Moisture AO  -> GPIO 34
    pH AO             -> GPIO 35
    DS18B20 DATA      -> GPIO 4
    LM35 OUT          -> GPIO 32
    DHT11 DATA        -> GPIO 27

    BMP280 SDA        -> GPIO 21
    BMP280 SCL        -> GPIO 22

    BH1750 SDA        -> GPIO 18
    BH1750 SCL        -> GPIO 19

    GPIO 16           -> NOT USED

  Serial baud rate: 115200

  DATA FORMAT:
  DATA,timestamp,soilADC,soilMoisture,
       phADC,phVoltage,pH,
       soilTemperature,roomTemperature,
       humidity,lightIntensity,
       airTemperature,pressure

  ============================================================
*/

#include <Wire.h>
#include <Adafruit_BMP280.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <DHT.h>


// ============================================================
//                      PIN DEFINITIONS
// ============================================================

// ---------- Analog Sensors ----------
#define SOIL_MOISTURE_PIN 34
#define PH_PIN            35
#define LM35_PIN          32

// ---------- Digital Sensors ----------
#define DS18B20_PIN       4

#define DHT_PIN           27
#define DHT_TYPE          DHT11

// ---------- BMP280 ----------
#define BMP_SDA           21
#define BMP_SCL           22

// ---------- BH1750 ----------
#define BH1750_SDA        18
#define BH1750_SCL        19
#define BH1750_ADDRESS    0x23


// ============================================================
//                SOIL MOISTURE CALIBRATION
// ============================================================
//
// Current calibration:
//   Dry / air  = 4095
//   Wet        = 2295
//
// These values can later be replaced with actual field
// calibration values.
//
// ============================================================

const float SOIL_DRY_ADC = 4095.0;
const float SOIL_WET_ADC = 2295.0;


// ============================================================
//                    pH CALIBRATION
// ============================================================
//
// Three-point calibration:
//
// pH       Voltage
// -----------------
// 3.666    1.733 V
// 6.677    1.203 V
// 9.599    0.669 V
//
// ============================================================

const float PH1 = 3.666;
const float V1  = 1.733;

const float PH2 = 6.677;
const float V2  = 1.203;

const float PH3 = 9.599;
const float V3  = 0.669;


// ============================================================
//                         OBJECTS
// ============================================================

Adafruit_BMP280 bmp;

OneWire oneWire(DS18B20_PIN);
DallasTemperature ds18b20(&oneWire);

DHT dht(DHT_PIN, DHT_TYPE);

// Separate I2C bus for BH1750
TwoWire BH1750_BUS = TwoWire(1);


// ============================================================
//                     SENSOR STATUS
// ============================================================

bool bmpOK    = false;
bool ds18b20OK = false;
bool bh1750OK = false;


// ============================================================
//                  FUNCTION: AVERAGE ADC
// ============================================================

int readAverageADC(int pin, int samples)
{
  long total = 0;

  for (int i = 0; i < samples; i++)
  {
    total += analogRead(pin);
    delay(5);
  }

  return total / samples;
}


// ============================================================
//                FUNCTION: CALCULATE SOIL MOISTURE
// ============================================================

float calculateSoilMoisture(int adc)
{
  float moisture =
      ((SOIL_DRY_ADC - adc) /
       (SOIL_DRY_ADC - SOIL_WET_ADC)) * 100.0;

  // Keep within 0-100 %
  moisture = constrain(moisture, 0.0, 100.0);

  return moisture;
}


// ============================================================
//                    FUNCTION: CALCULATE pH
// ============================================================
//
// Three-point linear regression
//
// ============================================================

float calculatePH(float voltage)
{
  float x1 = V1;
  float x2 = V2;
  float x3 = V3;

  float y1 = PH1;
  float y2 = PH2;
  float y3 = PH3;

  float n = 3.0;

  float sumX =
      x1 + x2 + x3;

  float sumY =
      y1 + y2 + y3;

  float sumXY =
      (x1 * y1) +
      (x2 * y2) +
      (x3 * y3);

  float sumX2 =
      (x1 * x1) +
      (x2 * x2) +
      (x3 * x3);

  float denominator =
      (n * sumX2) -
      (sumX * sumX);

  if (denominator == 0)
  {
    return NAN;
  }

  float slope =
      ((n * sumXY) -
       (sumX * sumY)) /
      denominator;

  float intercept =
      (sumY -
       (slope * sumX)) /
      n;

  float pH =
      (slope * voltage) +
      intercept;

  return pH;
}


// ============================================================
//                  FUNCTION: INITIALIZE BH1750
// ============================================================

bool initializeBH1750()
{
  // Start second I2C bus
  BH1750_BUS.begin(
      BH1750_SDA,
      BH1750_SCL,
      100000
  );

  delay(100);


  // Check device
  BH1750_BUS.beginTransmission(BH1750_ADDRESS);

  byte error =
      BH1750_BUS.endTransmission();

  if (error != 0)
  {
    return false;
  }


  // ----------------------------------------------------------
  // Power ON
  // ----------------------------------------------------------

  BH1750_BUS.beginTransmission(BH1750_ADDRESS);

  BH1750_BUS.write(0x01);

  error =
      BH1750_BUS.endTransmission();

  if (error != 0)
  {
    return false;
  }


  // ----------------------------------------------------------
  // Continuous High Resolution Mode
  // ----------------------------------------------------------

  BH1750_BUS.beginTransmission(BH1750_ADDRESS);

  BH1750_BUS.write(0x10);

  error =
      BH1750_BUS.endTransmission();

  if (error != 0)
  {
    return false;
  }

  delay(180);

  return true;
}


// ============================================================
//                    FUNCTION: READ BH1750
// ============================================================

float readBH1750()
{
  int received =
      BH1750_BUS.requestFrom(
          BH1750_ADDRESS,
          2
      );

  if (received != 2)
  {
    return NAN;
  }

  uint16_t highByte =
      BH1750_BUS.read();

  uint16_t lowByte =
      BH1750_BUS.read();

  uint16_t rawValue =
      (highByte << 8) |
      lowByte;

  float lux =
      rawValue / 1.2;

  return lux;
}


// ============================================================
//                 FUNCTION: PRINT SENSOR STATUS
// ============================================================

void printSensorStatus()
{
  Serial.println();
  Serial.println("================================================");
  Serial.println("             SENSOR STATUS");
  Serial.println("================================================");

  Serial.print("Soil Moisture : ");
  Serial.println("READY");

  Serial.print("pH Sensor     : ");
  Serial.println("READY / CONNECT WHEN AVAILABLE");

  Serial.print("DS18B20       : ");
  Serial.println(ds18b20OK ? "READY" : "NOT DETECTED");

  Serial.print("DHT11         : READY");

  Serial.println();

  Serial.print("BMP280        : ");
  Serial.println(bmpOK ? "READY" : "NOT DETECTED");

  Serial.print("BH1750        : ");
  Serial.println(bh1750OK ? "READY" : "NOT DETECTED");

  Serial.println("LM35          : AVAILABLE");

  Serial.println("================================================");
}


// ============================================================
//                           SETUP
// ============================================================

void setup()
{
  Serial.begin(115200);

  delay(2000);


  // ==========================================================
  // STARTUP MESSAGE
  // ==========================================================

  Serial.println();
  Serial.println();
  Serial.println("================================================");
  Serial.println("       SMART PADDY MONITORING SYSTEM");
  Serial.println("                 ESP32 NODE");
  Serial.println("================================================");
  Serial.println();


  // ==========================================================
  // ADC CONFIGURATION
  // ==========================================================

  analogReadResolution(12);

  analogSetPinAttenuation(
      SOIL_MOISTURE_PIN,
      ADC_11db
  );

  analogSetPinAttenuation(
      PH_PIN,
      ADC_11db
  );

  analogSetPinAttenuation(
      LM35_PIN,
      ADC_11db
  );


  // ==========================================================
  // BMP280 INITIALIZATION
  // ==========================================================

  Serial.println("Initializing BMP280...");

  Wire.begin(
      BMP_SDA,
      BMP_SCL
  );

  delay(100);


  // Try 0x76
  if (bmp.begin(0x76))
  {
    bmpOK = true;

    Serial.println(
        "BMP280 detected at address 0x76"
    );
  }

  // Try 0x77
  else if (bmp.begin(0x77))
  {
    bmpOK = true;

    Serial.println(
        "BMP280 detected at address 0x77"
    );
  }

  else
  {
    Serial.println(
        "BMP280 NOT detected"
    );
  }


  // ==========================================================
  // DS18B20 INITIALIZATION
  // ==========================================================

  Serial.println(
      "Initializing DS18B20..."
  );

  ds18b20.begin();

  int deviceCount =
      ds18b20.getDeviceCount();

  if (deviceCount > 0)
  {
    ds18b20OK = true;

    Serial.print(
        "DS18B20 detected. Devices: "
    );

    Serial.println(deviceCount);
  }

  else
  {
    Serial.println(
        "DS18B20 NOT detected"
    );
  }


  // ==========================================================
  // DHT11 INITIALIZATION
  // ==========================================================

  Serial.println(
      "Initializing DHT11..."
  );

  dht.begin();

  delay(1000);

  Serial.println(
      "DHT11 initialized"
  );


  // ==========================================================
  // BH1750 INITIALIZATION
  // ==========================================================

  Serial.println(
      "Initializing BH1750..."
  );

  bh1750OK =
      initializeBH1750();

  if (bh1750OK)
  {
    Serial.println(
        "BH1750 detected at address 0x23"
    );
  }

  else
  {
    Serial.println(
        "BH1750 NOT detected"
    );
  }


  // ==========================================================
  // PRINT FINAL STATUS
  // ==========================================================

  printSensorStatus();


  Serial.println();
  Serial.println(
      "System initialization complete."
  );

  Serial.println(
      "Starting sensor acquisition..."
  );

  Serial.println();
}


// ============================================================
//                            LOOP
// ============================================================

void loop()
{
  // ==========================================================
  // TIMESTAMP
  // ==========================================================

  unsigned long timestamp =
      millis();


  // ==========================================================
  // 1. SOIL MOISTURE
  // ==========================================================

  int soilADC =
      readAverageADC(
          SOIL_MOISTURE_PIN,
          10
      );

  float soilMoisture =
      calculateSoilMoisture(
          soilADC
      );


  // ==========================================================
  // 2. pH SENSOR
  // ==========================================================

  int phADC =
      readAverageADC(
          PH_PIN,
          10
      );

  float phVoltage =
      ((float)phADC / 4095.0) * 3.3;

  float pH =
      calculatePH(
          phVoltage
      );


  // ==========================================================
  // 3. DS18B20 SOIL TEMPERATURE
  // ==========================================================

  float soilTemperature =
      NAN;

  if (ds18b20OK)
  {
    ds18b20.requestTemperatures();

    float temperature =
        ds18b20.getTempCByIndex(0);

    if (
        temperature != DEVICE_DISCONNECTED_C &&
        temperature >= -55.0 &&
        temperature <= 125.0
       )
    {
      soilTemperature =
          temperature;
    }
  }


  // ==========================================================
  // 4. DHT11 TEMPERATURE + HUMIDITY
  // ==========================================================

  float roomTemperature =
      dht.readTemperature();

  float humidity =
      dht.readHumidity();


  // ==========================================================
  // 5. BMP280
  // ==========================================================

  float airTemperature =
      NAN;

  float pressure =
      NAN;

  if (bmpOK)
  {
    airTemperature =
        bmp.readTemperature();

    pressure =
        bmp.readPressure() / 100.0;
  }


  // ==========================================================
  // 6. BH1750 LIGHT INTENSITY
  // ==========================================================

  float lightIntensity =
      NAN;

  if (bh1750OK)
  {
    lightIntensity =
        readBH1750();
  }


  // ==========================================================
  // 7. LM35
  // ==========================================================
  //
  // Included but NOT used for project analysis.
  //
  // ==========================================================

  int lm35ADC =
      readAverageADC(
          LM35_PIN,
          10
      );

  float lm35Voltage =
      ((float)lm35ADC / 4095.0) * 3.3;

  float lm35Temperature =
      lm35Voltage * 100.0;


  // ==========================================================
  // HUMAN-READABLE SENSOR OUTPUT
  // ==========================================================

  Serial.println();
  Serial.println("================================================");
  Serial.println("              SENSOR READINGS");
  Serial.println("================================================");


  // ----------------------------------------------------------
  // Soil Moisture
  // ----------------------------------------------------------

  Serial.print(
      "Soil Moisture ADC       : "
  );

  Serial.println(
      soilADC
  );


  Serial.print(
      "Soil Moisture           : "
  );

  Serial.print(
      soilMoisture,
      2
  );

  Serial.println(" %");


  // ----------------------------------------------------------
  // pH
  // ----------------------------------------------------------

  Serial.print(
      "pH ADC                  : "
  );

  Serial.println(
      phADC
  );


  Serial.print(
      "pH Voltage              : "
  );

  Serial.print(
      phVoltage,
      3
  );

  Serial.println(" V");


  Serial.print(
      "pH                      : "
  );

  if (isnan(pH))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.println(
        pH,
        2
    );
  }


  // ----------------------------------------------------------
  // DS18B20
  // ----------------------------------------------------------

  Serial.print(
      "Soil Temperature        : "
  );

  if (isnan(soilTemperature))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        soilTemperature,
        2
    );

    Serial.println(" °C");
  }


  // ----------------------------------------------------------
  // DHT11
  // ----------------------------------------------------------

  Serial.print(
      "Room Temperature        : "
  );

  if (isnan(roomTemperature))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        roomTemperature,
        2
    );

    Serial.println(" °C");
  }


  Serial.print(
      "Humidity                : "
  );

  if (isnan(humidity))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        humidity,
        2
    );

    Serial.println(" %");
  }


  // ----------------------------------------------------------
  // BMP280
  // ----------------------------------------------------------

  Serial.print(
      "Air Temperature        : "
  );

  if (isnan(airTemperature))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        airTemperature,
        2
    );

    Serial.println(" °C");
  }


  Serial.print(
      "Atmospheric Pressure   : "
  );

  if (isnan(pressure))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        pressure,
        2
    );

    Serial.println(" hPa");
  }


  // ----------------------------------------------------------
  // BH1750
  // ----------------------------------------------------------

  Serial.print(
      "Light Intensity        : "
  );

  if (isnan(lightIntensity))
  {
    Serial.println("NaN");
  }

  else
  {
    Serial.print(
        lightIntensity,
        2
    );

    Serial.println(" lux");
  }


  // ----------------------------------------------------------
  // LM35
  // ----------------------------------------------------------

  Serial.print(
      "LM35 Temperature       : "
  );

  Serial.print(
      lm35Temperature,
      2
  );

  Serial.println(
      " °C (not used)"
  );


  Serial.println(
      "================================================"
  );


  // ==========================================================
  // MACHINE-READABLE DATA
  // ==========================================================
  //
  // This line is intended for Raspberry Pi / CSV logging.
  //
  // ==========================================================

  Serial.print("DATA,");

  Serial.print(timestamp);
  Serial.print(",");

  // Soil ADC
  Serial.print(soilADC);
  Serial.print(",");

  // Soil moisture
  Serial.print(soilMoisture, 2);
  Serial.print(",");

  // pH ADC
  Serial.print(phADC);
  Serial.print(",");

  // pH voltage
  Serial.print(phVoltage, 3);
  Serial.print(",");

  // pH
  if (isnan(pH))
    Serial.print("NaN");
  else
    Serial.print(pH, 2);

  Serial.print(",");

  // Soil temperature
  if (isnan(soilTemperature))
    Serial.print("NaN");
  else
    Serial.print(soilTemperature, 2);

  Serial.print(",");

  // Room temperature
  if (isnan(roomTemperature))
    Serial.print("NaN");
  else
    Serial.print(roomTemperature, 2);

  Serial.print(",");

  // Humidity
  if (isnan(humidity))
    Serial.print("NaN");
  else
    Serial.print(humidity, 2);

  Serial.print(",");

  // Light intensity
  if (isnan(lightIntensity))
    Serial.print("NaN");
  else
    Serial.print(lightIntensity, 2);

  Serial.print(",");

  // Air temperature
  if (isnan(airTemperature))
    Serial.print("NaN");
  else
    Serial.print(airTemperature, 2);

  Serial.print(",");

  // Pressure
  if (isnan(pressure))
    Serial.print("NaN");
  else
    Serial.print(pressure, 2);

  Serial.println();


  // ==========================================================
  // SAMPLING INTERVAL
  // ==========================================================

  delay(5000);
}
