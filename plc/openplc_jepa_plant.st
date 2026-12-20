(* ============================================================================
 * LeJEPA-Signals (Phase 5) — OpenPLC v3 (IEC 61131-3 Structured Text)
 * Live Industrial Closed-Loop Plant (20 Hz cyclic task, T#50ms) + Modbus TCP
 *
 * OpenPLC v3 Modbus TCP Register Map (localhost:502):
 *   Holding Regs 2048..2049 (%MD0,  REAL) : Setpoint          (20..80 %, LeJEPA act)
 *   Holding Regs 2050..2051 (%MD1,  REAL) : ProcessValue      (0..100 %, LeJEPA obs[0])
 *   Holding Regs 2052..2053 (%MD2,  REAL) : ValveOutput       (0..100 %, LeJEPA obs[1])
 *   Holding Regs 2054..2055 (%MD3,  REAL) : MotorCurrent      (A,        LeJEPA obs[2])
 *   Holding Regs 2056..2057 (%MD4,  REAL) : TempSensor        (deg C,    LeJEPA obs[3])
 *   Holding Regs 2058..2059 (%MD5,  REAL) : AuxNoise1         (EMI #1,   LeJEPA obs[4])
 *   Holding Regs 2060..2061 (%MD6,  REAL) : AuxNoise2         (EMI #2,   LeJEPA obs[5])
 *   Holding Regs 2062..2063 (%MD7,  REAL) : JEPA_AnomalyScore (written by PyTorch GPU)
 *   Holding Regs 2064..2065 (%MD8,  REAL) : JEPA_Threshold    (written by PyTorch GPU)
 *   Holding Regs 2066..2067 (%MD9,  DINT) : CycleCount        (monotonic 20 Hz tick)
 *   Holding Regs 2068..2069 (%MD10, DINT) : JEPA_Heartbeat    (written by PyTorch GPU)
 *   Holding Reg  1024       (%MW0,  INT)  : FaultMode         (0..4 live injection)
 *   Coil 0                  (%QX0.0, BOOL): AutoSweep         (TRUE = 4-regime SP)
 *   Coil 1                  (%QX0.1, BOOL): JEPA_FaultFlag    (written by PyTorch GPU)
 *   Coil 2                  (%QX0.2, BOOL): ResetPlant        (pulse TRUE to reset)
 * ============================================================================ *)

PROGRAM JEPA_Plant_Main
  VAR
    (* Public Modbus TCP mapped tags *)
    Setpoint          AT %MD0  : REAL := 50.0;
    ProcessValue      AT %MD1  : REAL := 50.0;
    ValveOutput       AT %MD2  : REAL := 50.0;
    MotorCurrent      AT %MD3  : REAL := 8.0;
    TempSensor        AT %MD4  : REAL := 45.0;
    AuxNoise1         AT %MD5  : REAL := 0.0;
    AuxNoise2         AT %MD6  : REAL := 0.0;
    JEPA_AnomalyScore AT %MD7  : REAL := 0.0;
    JEPA_Threshold    AT %MD8  : REAL := 2.0;
    CycleCount        AT %MD9  : DINT := 0;
    JEPA_Heartbeat    AT %MD10 : DINT := 0;
    FaultMode         AT %MW0  : INT  := 0;
    AutoSweep         AT %QX0.0 : BOOL := TRUE;
    JEPA_FaultFlag    AT %QX0.1 : BOOL := FALSE;
    ResetPlant        AT %QX0.2 : BOOL := FALSE;
  END_VAR
  VAR
    (* Internal physical plant & PRNG state *)
    Int_SimTime    : REAL := 0.0;
    Int_SpFilt     : REAL := 50.0;
    Int_PiInteg    : REAL := 0.0;
    Int_ValvePos   : REAL := 50.0;
    Int_PlantX1    : REAL := 50.0;
    Int_PlantX2    : REAL := 50.0;
    Int_TempState  : REAL := 45.0;
    Int_DriftAccum : REAL := 0.0;
    Int_Rng1       : DINT := 12345;
    Int_Rng2       : DINT := 54321;

    (* Temporary cycle locals *)
    ts       : REAL;
    tPhase   : REAL;
    spTarget : REAL;
    err      : REAL;
    uCmd     : REAL;
    gain     : REAL;
    loadDist : REAL;
    pvBias   : REAL;
    effU     : REAL;
    tempEq   : REAL;
    n1       : REAL;
    n2       : REAL;
    n3       : REAL;
    n4       : REAL;
    r1       : DINT;
    r2       : DINT;
  END_VAR

  ts := 0.05;

  (* Optional plant reset pulse *)
  IF ResetPlant THEN
    Int_SimTime    := 0.0;
    Int_SpFilt     := 50.0;
    Int_PiInteg    := 0.0;
    Int_ValvePos   := 50.0;
    Int_PlantX1    := 50.0;
    Int_PlantX2    := 50.0;
    Int_TempState  := 45.0;
    Int_DriftAccum := 0.0;
    Setpoint       := 50.0;
    ProcessValue   := 50.0;
    ValveOutput    := 50.0;
    MotorCurrent   := 8.0;
    TempSensor     := 45.0;
    ResetPlant     := FALSE;
  END_IF;

  (* Overflow-safe 16-bit LCG noise generators *)
  r1 := (Int_Rng1 * 25173 + 13849) MOD 65536;
  IF r1 < 0 THEN r1 := r1 + 65536; END_IF;
  n1 := (DINT_TO_REAL(r1) / 32768.0) - 1.0;

  r1 := (r1 * 25173 + 13849) MOD 65536;
  IF r1 < 0 THEN r1 := r1 + 65536; END_IF;
  n2 := (DINT_TO_REAL(r1) / 32768.0) - 1.0;
  Int_Rng1 := r1;

  r2 := (Int_Rng2 * 25173 + 13849) MOD 65536;
  IF r2 < 0 THEN r2 := r2 + 65536; END_IF;
  n3 := (DINT_TO_REAL(r2) / 32768.0) - 1.0;

  r2 := (r2 * 25173 + 13849) MOD 65536;
  IF r2 < 0 THEN r2 := r2 + 65536; END_IF;
  n4 := (DINT_TO_REAL(r2) / 32768.0) - 1.0;
  Int_Rng2 := r2;

  (* Advance 20.0 s 4-regime industrial recipe clock *)
  Int_SimTime := Int_SimTime + ts;
  tPhase := Int_SimTime;
  WHILE tPhase >= 20.0 DO
    tPhase := tPhase - 20.0;
  END_WHILE;

  IF AutoSweep THEN
    IF tPhase < 5.0 THEN
      spTarget := 50.0 + 20.0 * SIN(1.25 * tPhase) + 8.0 * COS(2.60 * tPhase);
    ELSIF tPhase < 10.0 THEN
      IF (tPhase - 5.0) < 2.5 THEN
        spTarget := 24.0 + 20.8 * (tPhase - 5.0);
      ELSE
        spTarget := 76.0 - 20.8 * (tPhase - 7.5);
      END_IF;
    ELSIF tPhase < 15.0 THEN
      IF tPhase < 11.0 THEN
        spTarget := 30.0;
      ELSIF tPhase < 12.0 THEN
        spTarget := 70.0;
      ELSIF tPhase < 13.0 THEN
        spTarget := 42.0;
      ELSIF tPhase < 14.0 THEN
        spTarget := 75.0;
      ELSE
        spTarget := 34.0;
      END_IF;
    ELSE
      spTarget := 50.0 + 17.0 * SIN(1.80 * (tPhase - 15.0)) + 10.0 * SIN(3.40 * (tPhase - 15.0));
    END_IF;
    Int_SpFilt := 0.78 * Int_SpFilt + 0.22 * spTarget;
    Setpoint := Int_SpFilt;
  END_IF;

  IF Setpoint < 15.0 THEN
    Setpoint := 15.0;
  ELSIF Setpoint > 85.0 THEN
    Setpoint := 85.0;
  END_IF;

  (* PI Controller *)
  err := Setpoint - ProcessValue;
  Int_PiInteg := Int_PiInteg + 0.95 * err * ts;
  IF Int_PiInteg > 45.0 THEN
    Int_PiInteg := 45.0;
  ELSIF Int_PiInteg < -45.0 THEN
    Int_PiInteg := -45.0;
  END_IF;

  uCmd := 50.0 + 1.55 * err + Int_PiInteg;
  IF uCmd > 100.0 THEN
    uCmd := 100.0;
  ELSIF uCmd < 0.0 THEN
    uCmd := 0.0;
  END_IF;
  ValveOutput := uCmd;

  (* Live Fault Injection Modes (0=Healthy, 1=Stiction, 2=Drift, 3=Load, 4=GainDrop) *)
  gain := 1.0;
  loadDist := 0.0;
  pvBias := 0.0;

  IF FaultMode = 1 THEN
    IF ABS(uCmd - Int_ValvePos) >= 20.0 THEN
      Int_ValvePos := Int_ValvePos + 0.85 * (uCmd - Int_ValvePos);
    END_IF;
    Int_DriftAccum := 0.0;
  ELSE
    Int_ValvePos := Int_ValvePos + (ts / 0.18) * (uCmd - Int_ValvePos);
    IF FaultMode = 2 THEN
      Int_DriftAccum := Int_DriftAccum + 2.4 * ts;
      IF Int_DriftAccum > 20.0 THEN
        Int_DriftAccum := 20.0;
      END_IF;
      pvBias := Int_DriftAccum;
    ELSE
      Int_DriftAccum := 0.0;
    END_IF;

    IF FaultMode = 3 THEN
      loadDist := 24.0;
    ELSIF FaultMode = 4 THEN
      gain := 0.52;
    END_IF;
  END_IF;

  (* Second-order physical plant *)
  effU := gain * Int_ValvePos - loadDist;
  Int_PlantX1 := Int_PlantX1 + (ts / 0.35) * (effU - Int_PlantX1);
  Int_PlantX2 := Int_PlantX2 + (ts / 0.25) * (Int_PlantX1 - Int_PlantX2);

  ProcessValue := Int_PlantX2 + pvBias + 0.30 * n1;
  IF ProcessValue > 100.0 THEN
    ProcessValue := 100.0;
  ELSIF ProcessValue < 0.0 THEN
    ProcessValue := 0.0;
  END_IF;

  (* Coupled Motor Current & Thermal Channel *)
  MotorCurrent := 2.5 + 0.115 * Int_ValvePos
                  + 0.085 * loadDist
                  + 0.045 * ABS(uCmd - Int_ValvePos)
                  + 0.12 * n2;
  IF MotorCurrent < 0.5 THEN
    MotorCurrent := 0.5;
  END_IF;

  tempEq := 35.0 + 0.13 * MotorCurrent * MotorCurrent + 0.10 * loadDist;
  Int_TempState := Int_TempState + (ts / 4.0) * (tempEq - Int_TempState);
  TempSensor := Int_TempState + 0.05 * n1;

  (* Two uncoupled EMI distractors *)
  AuxNoise1 := 0.50 * AuxNoise1 + 2.2 * n3;
  AuxNoise2 := 0.25 * AuxNoise2 + 2.5 * n4;

  (* Monotonic 20 Hz PLC scan counter *)
  CycleCount := CycleCount + 1;
END_PROGRAM


CONFIGURATION Config0
  RESOURCE Res0 ON PLC
    TASK task_50ms(INTERVAL := T#50ms, PRIORITY := 0);
    PROGRAM instance0 WITH task_50ms : JEPA_Plant_Main;
  END_RESOURCE
END_CONFIGURATION
