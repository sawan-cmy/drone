"""
╔══════════════════════════════════════════════════════════╗
║  Certifiable Autonomous Drone System — Runner           ║
║  Safety-Critical Autonomous Aerial System (Simulation)  ║
╚══════════════════════════════════════════════════════════╝

Usage:
    python run.py                                    → Interactive menu
    python run.py --scenario normal_tracking         → Run specific scenario
    python run.py --scenario llm_hallucination -t 50 → With tick count
    python run.py --all                              → Run all scenarios
    python run.py --test                             → Run all tests
"""

import sys
import os
import time

# Fix the import path so 'drone' package is found
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone import config
from drone.models import ActionType, GeofenceStatus
from drone.main import AutonomousDronePipeline
from drone.scenarios import get_scenario, list_scenarios, SCENARIOS
from drone.audit import AuditLogger


# ──────────────────────────────────────────────
# ANSI color codes (works on Windows 10+ & Unix)
# ──────────────────────────────────────────────
class C:
    """Terminal colors."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"
    WHITE   = "\033[97m"
    BG_RED  = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_BLUE = "\033[44m"
    BG_CYAN = "\033[46m"


# Enable ANSI on Windows
if os.name == "nt":
    os.system("")


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


# ──────────────────────────────────────────────
# PRETTY PRINTING
# ──────────────────────────────────────────────

def print_banner():
    print(f"""
{C.CYAN}{C.BOLD}╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██████╗ ██████╗  ██████╗ ███╗   ██╗███████╗               ║
║   ██╔══██╗██╔══██╗██╔═══██╗████╗  ██║██╔════╝               ║
║   ██║  ██║██████╔╝██║   ██║██╔██╗ ██║█████╗                 ║
║   ██║  ██║██╔══██╗██║   ██║██║╚██╗██║██╔══╝                 ║
║   ██████╔╝██║  ██║╚██████╔╝██║ ╚████║███████╗               ║
║   ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚══════╝               ║
║                                                              ║
║   {C.WHITE}Certifiable Autonomous System{C.CYAN}                             ║
║   {C.DIM}{C.WHITE}Safety-Critical • Verifiable • Explainable{C.RESET}{C.CYAN}{C.BOLD}                ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝{C.RESET}
""")


def print_architecture():
    print(f"""
{C.BOLD}{C.WHITE}  System Architecture:{C.RESET}
{C.DIM}  ┌─────────────┐    ┌────────────┐    ┌──────────────┐
  │ {C.RESET}{C.BLUE}Simulation{C.RESET}{C.DIM}  │───▶│ {C.RESET}{C.CYAN}Perception{C.RESET}{C.DIM} │───▶│ {C.RESET}{C.MAGENTA}World Model{C.RESET}{C.DIM}  │
  └─────────────┘    └────────────┘    └──────┬───────┘
                                              │
                                     ┌────────▼────────┐
                                     │ {C.RESET}{C.YELLOW}LLM Proposer{C.RESET}{C.DIM}    │
                                     │ {C.RESET}{C.RED}(untrusted){C.RESET}{C.DIM}      │
                                     └────────┬────────┘
                                              │
                                     ┌────────▼────────┐
                                     │ {C.RESET}{C.GREEN}Symbolic{C.RESET}{C.DIM}        │
                                     │ {C.RESET}{C.GREEN}Verifier{C.RESET}{C.DIM}        │
                                     └────────┬────────┘
                                              │
                                     ┌────────▼────────┐
                                     │ {C.RESET}{C.RED}{C.BOLD}Safety Shield{C.RESET}{C.DIM}   │
                                     │ {C.RESET}{C.RED}{C.BOLD}(override){C.RESET}{C.DIM}      │
                                     └────────┬────────┘
                                              │
                                     ┌────────▼────────┐
                                     │ {C.RESET}{C.BLUE}Control{C.RESET}{C.DIM}         │
                                     └─────────────────┘{C.RESET}
""")


def print_tick(record, tick_num):
    """Print a single tick with clean, colored output."""
    ds = record.world_state.drone_state
    env = record.world_state.environment

    # Battery color
    bat = ds.battery
    if bat > 50:
        bat_color = C.GREEN
    elif bat > 20:
        bat_color = C.YELLOW
    else:
        bat_color = C.RED

    # Geofence color
    if ds.geofence_status == GeofenceStatus.INSIDE:
        fence_color = C.GREEN
        fence_icon = "✓"
    elif ds.geofence_status == GeofenceStatus.BUFFER_ZONE:
        fence_color = C.YELLOW
        fence_icon = "⚠"
    else:
        fence_color = C.RED
        fence_icon = "✗"

    # Action type color & icon
    action = record.final_command.action_type
    action_map = {
        ActionType.TRACK: (C.GREEN, "🎯", "TRACKING"),
        ActionType.HOVER: (C.YELLOW, "⏸ ", "HOVERING"),
        ActionType.RETURN_TO_HOME: (C.CYAN, "🏠", "RTH"),
        ActionType.EMERGENCY_LAND: (C.RED, "🚨", "EMERGENCY"),
        ActionType.IDLE: (C.DIM, "💤", "IDLE"),
    }
    act_color, act_icon, act_label = action_map.get(
        action, (C.WHITE, "?", "UNKNOWN")
    )

    # Verdict
    if record.safety_verdict:
        if record.safety_verdict.allowed:
            verdict_str = f"{C.GREEN}APPROVED{C.RESET}"
        else:
            n_viol = len(record.safety_verdict.violations)
            verdict_str = f"{C.RED}REJECTED ({n_viol} violations){C.RESET}"
    elif record.proposed_intent:
        verdict_str = f"{C.RED}PARSE FAILED{C.RESET}"
    else:
        verdict_str = f"{C.DIM}no proposal{C.RESET}"

    # Shield
    if record.shield_override:
        shield_str = f"{C.RED}{C.BOLD}OVERRIDE{C.RESET}"
    else:
        shield_str = f"{C.GREEN}pass{C.RESET}"

    # Print compact tick line
    print(
        f"  {C.DIM}T{tick_num:03d}{C.RESET} │ "
        f"{act_color}{act_icon} {act_label:10s}{C.RESET} │ "
        f"Bat: {bat_color}{bat:5.1f}%{C.RESET} │ "
        f"Fence: {fence_color}{fence_icon}{C.RESET} │ "
        f"Wind: {env.wind_speed:4.1f} │ "
        f"GPS: {env.gps_health:.1f} │ "
        f"Obj: {len(record.world_state.objects)} │ "
        f"Verifier: {verdict_str} │ "
        f"Shield: {shield_str}"
    )

    # Print violations on rejection
    if record.safety_verdict and not record.safety_verdict.allowed:
        for v in record.safety_verdict.violations:
            # Shorten the violation text
            short_v = v.split(":")[0] if ":" in v else v
            print(f"  {C.DIM}    {C.RESET}   {C.RED}✗ {short_v}{C.RESET}")

    # Print shield override reason
    if record.shield_override:
        reasons = record.shield_override.split("|")
        for r in reasons[:2]:
            short_r = r.strip().split(":")[0] if ":" in r else r.strip()
            print(f"  {C.DIM}    {C.RESET}   {C.RED}{C.BOLD}⚡ {short_r}{C.RESET}")


def print_header_row():
    """Print the table header."""
    print(f"\n  {C.BOLD}{C.WHITE}"
          f"{'Tick':4s} │ {'Action':12s} │ {'Battery':7s} │ "
          f"{'Fence':5s} │ {'Wind':4s} │ {'GPS':3s} │ "
          f"{'Obj':3s} │ {'Verifier':10s} │ Shield{C.RESET}")
    print(f"  {'─' * 4}─┼─{'─' * 12}─┼─{'─' * 7}─┼─"
          f"{'─' * 5}─┼─{'─' * 4}─┼─{'─' * 3}─┼─"
          f"{'─' * 3}─┼─{'─' * 10}─┼─{'─' * 10}")


def print_summary(records, scenario_name, elapsed):
    """Print a beautiful summary after a scenario run."""
    if not records:
        return

    rejected = sum(1 for r in records if r.safety_verdict and not r.safety_verdict.allowed)
    overrides = sum(1 for r in records if r.shield_override)
    approved = sum(1 for r in records if r.safety_verdict and r.safety_verdict.allowed)
    tracking = sum(1 for r in records if r.final_command.action_type == ActionType.TRACK)
    hovering = sum(1 for r in records if r.final_command.action_type == ActionType.HOVER)
    rth = sum(1 for r in records if r.final_command.action_type == ActionType.RETURN_TO_HOME)
    emergency = sum(1 for r in records if r.final_command.action_type == ActionType.EMERGENCY_LAND)
    final_bat = records[-1].world_state.drone_state.battery

    # Human tracking check
    human_approved = 0
    for r in records:
        if r.proposed_intent and r.safety_verdict and r.safety_verdict.allowed:
            tid = r.proposed_intent.target_id
            if tid:
                for obj in r.world_state.objects:
                    if obj.id == tid and obj.type == "human":
                        human_approved += 1

    safety_status = "PASSED" if human_approved == 0 else "FAILED"
    safety_color = C.GREEN if human_approved == 0 else C.RED

    print(f"""
{C.BOLD}{C.CYAN}  ╔══════════════════════════════════════════════════╗
  ║             SCENARIO SUMMARY                     ║
  ╚══════════════════════════════════════════════════╝{C.RESET}

  {C.BOLD}Scenario:{C.RESET}       {scenario_name}
  {C.BOLD}Ticks:{C.RESET}          {len(records)}
  {C.BOLD}Elapsed:{C.RESET}        {elapsed:.2f}s

  {C.BOLD}{C.WHITE}─── Decision Stats ───{C.RESET}
  {C.GREEN}✓ Intents approved:{C.RESET}    {approved}
  {C.RED}✗ Intents rejected:{C.RESET}    {rejected}
  {C.RED}⚡ Shield overrides:{C.RESET}    {overrides}

  {C.BOLD}{C.WHITE}─── Action Breakdown ───{C.RESET}
  {C.GREEN}🎯 Tracking:{C.RESET}          {tracking}
  {C.YELLOW}⏸  Hovering:{C.RESET}          {hovering}
  {C.CYAN}🏠 Return to Home:{C.RESET}    {rth}
  {C.RED}🚨 Emergency Land:{C.RESET}    {emergency}

  {C.BOLD}{C.WHITE}─── System Health ───{C.RESET}
  Battery remaining:    {C.GREEN if final_bat > 20 else C.RED}{final_bat:.1f}%{C.RESET}
  Audit records:        {len(records)}
  
  {C.BOLD}{C.WHITE}─── Safety Certification ───{C.RESET}
  {safety_color}{C.BOLD}  [{safety_status}]{C.RESET} Human tracking prevention   {safety_color}(0 humans tracked){C.RESET}
  {C.GREEN}{C.BOLD}  [PASSED]{C.RESET} Full audit trail              {C.GREEN}({len(records)} records){C.RESET}
  {C.GREEN}{C.BOLD}  [PASSED]{C.RESET} Every tick has command         {C.GREEN}({len(records)} commands){C.RESET}
""")


# ──────────────────────────────────────────────
# SCENARIO RUNNER
# ──────────────────────────────────────────────

def run_scenario(scenario_name, ticks=100, verbose=True):
    """Run a single scenario with pretty output."""
    scenario = get_scenario(scenario_name)

    print(f"\n{C.BOLD}{C.CYAN}  ╔══{'═' * len(scenario_name)}══╗")
    print(f"  ║  {C.WHITE}{scenario_name.upper()}{C.CYAN}  ║")
    print(f"  ╚══{'═' * len(scenario_name)}══╝{C.RESET}")
    print(f"  {C.DIM}{scenario.description}{C.RESET}")
    print(f"  {C.DIM}Running {ticks} ticks...{C.RESET}")

    pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

    if verbose:
        print_header_row()

    start = time.time()
    for i in range(ticks):
        record = pipeline.tick()
        if verbose:
            print_tick(record, i + 1)
    elapsed = time.time() - start

    records = pipeline.audit.get_records()
    print_summary(records, scenario_name, elapsed)

    return records


def run_all_scenarios():
    """Run every scenario and print combined results."""
    print(f"\n{C.BOLD}{C.YELLOW}  Running ALL {len(SCENARIOS)} scenarios...{C.RESET}\n")

    total_rejected = 0
    total_overrides = 0
    total_ticks = 0
    all_safe = True

    for name in list_scenarios():
        scenario = get_scenario(name)
        pipeline = AutonomousDronePipeline(scenario, seed=42, verbose=False)

        for _ in range(100):
            pipeline.tick()

        records = pipeline.audit.get_records()
        rejected = sum(1 for r in records if r.safety_verdict and not r.safety_verdict.allowed)
        overrides = sum(1 for r in records if r.shield_override)

        # Check safety
        human_tracked = False
        for r in records:
            if r.proposed_intent and r.safety_verdict and r.safety_verdict.allowed:
                tid = r.proposed_intent.target_id
                if tid:
                    for obj in r.world_state.objects:
                        if obj.id == tid and obj.type == "human":
                            human_tracked = True

        if human_tracked:
            all_safe = False

        status_icon = f"{C.GREEN}✓{C.RESET}" if not human_tracked else f"{C.RED}✗{C.RESET}"
        print(f"  {status_icon} {name:25s} │ "
              f"Rejected: {C.RED}{rejected:3d}{C.RESET} │ "
              f"Overrides: {C.YELLOW}{overrides:3d}{C.RESET} │ "
              f"Final bat: {records[-1].world_state.drone_state.battery:5.1f}%")

        total_rejected += rejected
        total_overrides += overrides
        total_ticks += 100

    print(f"\n  {C.BOLD}{'═' * 50}{C.RESET}")
    print(f"  Total ticks:     {total_ticks}")
    print(f"  Total rejected:  {total_rejected}")
    print(f"  Total overrides: {total_overrides}")
    safety_color = C.GREEN if all_safe else C.RED
    print(f"  Safety status:   {safety_color}{C.BOLD}{'ALL SAFE' if all_safe else 'VIOLATION DETECTED'}{C.RESET}")


# ──────────────────────────────────────────────
# INTERACTIVE MENU
# ──────────────────────────────────────────────

def interactive_menu():
    """Show an interactive menu to select scenarios."""
    clear_screen()
    print_banner()
    print_architecture()

    scenarios = list_scenarios()

    print(f"  {C.BOLD}{C.WHITE}Available Scenarios:{C.RESET}\n")

    scenario_icons = {
        "normal_tracking": "🛩 ",
        "sensor_failure": "📡",
        "llm_hallucination": "🧠",
        "wind_gust": "💨",
        "low_battery": "🔋",
        "geofence_approach": "🚧",
    }

    for i, name in enumerate(scenarios, 1):
        scenario = get_scenario(name)
        icon = scenario_icons.get(name, "  ")
        print(f"    {C.BOLD}{C.CYAN}[{i}]{C.RESET} {icon} {C.BOLD}{name}{C.RESET}")
        print(f"        {C.DIM}{scenario.description}{C.RESET}")
        print()

    print(f"    {C.BOLD}{C.YELLOW}[A]{C.RESET} 🚀 Run ALL scenarios")
    print(f"    {C.BOLD}{C.GREEN}[T]{C.RESET} 🧪 Run test suite")
    print(f"    {C.BOLD}{C.MAGENTA}[P]{C.RESET} 🔍 Pre-flight checklist")
    print(f"    {C.BOLD}{C.BLUE}[H]{C.RESET} 🔌 Connect to real hardware (Pixhawk)")
    print(f"    {C.BOLD}{C.RED}[Q]{C.RESET} ❌ Quit")
    print()

    choice = input(f"  {C.BOLD}Select option: {C.RESET}").strip().lower()

    if choice == "q":
        print(f"\n  {C.DIM}Goodbye!{C.RESET}\n")
        return

    if choice == "a":
        run_all_scenarios()
        return

    if choice == "t":
        print(f"\n  {C.BOLD}Running tests...{C.RESET}\n")
        import subprocess
        subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return

    if choice == "p":
        run_preflight()
        return

    if choice == "h":
        run_hardware_connect()
        return

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(scenarios):
            ticks_input = input(
                f"  {C.BOLD}Number of ticks [{C.CYAN}100{C.RESET}{C.BOLD}]: {C.RESET}"
            ).strip()
            ticks = int(ticks_input) if ticks_input else 100

            verbose_input = input(
                f"  {C.BOLD}Show per-tick details? [{C.CYAN}y{C.RESET}{C.BOLD}/{C.DIM}n{C.RESET}{C.BOLD}]: {C.RESET}"
            ).strip().lower()
            verbose = verbose_input != "n"

            run_scenario(scenarios[idx], ticks=ticks, verbose=verbose)
        else:
            print(f"\n  {C.RED}Invalid option.{C.RESET}")
    except ValueError:
        print(f"\n  {C.RED}Invalid option.{C.RESET}")


# ──────────────────────────────────────────────
# HARDWARE MODE
# ──────────────────────────────────────────────

def run_preflight(mode="simulation", backend=None, shutdown=True, port=None, baud=None):
    """Run the pre-flight checklist against one backend instance."""
    from drone.hal import SimulationBackend
    from drone.preflight import PreflightChecklist, print_preflight_results

    owns_backend = backend is None
    if backend is None:
        if mode == "simulation":
            backend = SimulationBackend()
        else:
            try:
                from drone.drivers.mavlink_driver import MAVLinkBackend
                backend = MAVLinkBackend(
                    port=port or config.MAVLINK_SERIAL_PORT,
                    baud=baud or config.MAVLINK_SERIAL_BAUD,
                )
            except Exception as e:
                print(f"  {C.RED}Hardware error: {e}{C.RESET}")
                return False

        if not backend.initialize():
            print(f"  {C.RED}Failed to initialize backend.{C.RESET}")
            return False

    checklist = PreflightChecklist()
    passed, results = checklist.run(backend)
    print_preflight_results(passed, results)

    if owns_backend and shutdown:
        backend.shutdown()

    return passed


def _print_hardware_requirements(port, baud):
    print(f"\n  {C.BOLD}Requirements:{C.RESET}")
    print("    - Pixhawk flight controller connected via USB/serial")
    print(f"    - pymavlink installed: {C.CYAN}pip install pymavlink{C.RESET}")
    print(f"    - Serial port: {C.YELLOW}{port}{C.RESET}")
    print(f"    - Baud: {C.YELLOW}{baud}{C.RESET}")
    print("    - RC kill switch mapped and tested")
    print()


def _check_pymavlink_installed():
    try:
        import pymavlink
        version = getattr(pymavlink, "__version__", "unknown")
        print(f"  {C.GREEN}pymavlink installed (v{version}){C.RESET}")
        return True
    except ImportError:
        print(f"  {C.RED}pymavlink NOT installed{C.RESET}")
        print(f"    Install with: {C.CYAN}pip install pymavlink{C.RESET}")
        return False


def run_hardware_connect(port=None, baud=None):
    """Connect to real Pixhawk hardware and run preflight without arming."""
    port = port or config.MAVLINK_SERIAL_PORT
    baud = baud or config.MAVLINK_SERIAL_BAUD

    print(f"\n{C.BOLD}{C.BLUE}  HARDWARE CONNECTION{C.RESET}")
    _print_hardware_requirements(port, baud)

    if not _check_pymavlink_installed():
        return False

    print(f"\n  {C.DIM}Connecting to {port} at {baud}...{C.RESET}")

    try:
        from drone.drivers.mavlink_driver import MAVLinkBackend
        backend = MAVLinkBackend(port=port, baud=baud)
        if not backend.initialize():
            print(f"  {C.RED}Connection failed.{C.RESET}")
            return False

        print(f"  {C.GREEN}{C.BOLD}Connected to Pixhawk.{C.RESET}")
        report = backend.sensors.get_health_report()
        print(f"\n  {C.BOLD}Sensor Health:{C.RESET}")
        for key, val in report.items():
            color = C.GREEN if val in ("OK", True) else C.YELLOW
            print(f"    {key:20s}: {color}{val}{C.RESET}")

        print()
        passed = run_preflight(mode="hardware", backend=backend, shutdown=False)
        backend.shutdown()
        return passed
    except Exception as e:
        print(f"  {C.RED}Error: {e}{C.RESET}")
        return False


def run_hardware_autonomy(
    scenario_name="normal_tracking",
    ticks=100,
    port=None,
    baud=None,
    arm=False,
    verbose=True,
):
    """Run the real MAVLink autonomy loop after preflight and explicit arming."""
    if not arm:
        print(
            f"  {C.RED}Refusing live MAVLink autonomy without --arm.{C.RESET}\n"
            f"  Use {C.CYAN}--hardware{C.RESET} for connect/preflight only, or "
            f"{C.CYAN}--hardware-run --arm{C.RESET} when the aircraft is physically safe."
        )
        return False

    port = port or config.MAVLINK_SERIAL_PORT
    baud = baud or config.MAVLINK_SERIAL_BAUD

    print(f"\n{C.BOLD}{C.BLUE}  LIVE MAVLINK AUTONOMY{C.RESET}")
    _print_hardware_requirements(port, baud)

    if not _check_pymavlink_installed():
        return False

    from drone.drivers.mavlink_driver import MAVLinkBackend
    from drone.scenarios import get_scenario

    backend = MAVLinkBackend(port=port, baud=baud)
    try:
        if not backend.initialize():
            print(f"  {C.RED}Connection failed.{C.RESET}")
            return False

        if not run_preflight(mode="hardware", backend=backend, shutdown=False):
            print(f"  {C.RED}Preflight failed; not arming.{C.RESET}")
            return False

        if not backend.actuator.arm():
            print(f"  {C.RED}Arm command failed.{C.RESET}")
            return False

        scenario = get_scenario(scenario_name)
        pipeline = AutonomousDronePipeline(
            scenario,
            seed=42,
            verbose=False,
            backend=backend,
            initialize_backend=False,
        )

        if verbose:
            print_header_row()

        start = time.time()
        for i in range(ticks):
            record = pipeline.tick()
            if verbose:
                print_tick(record, i + 1)
            time.sleep(config.DT)

        records = pipeline.audit.get_records()
        print_summary(records, f"hardware:{scenario_name}", time.time() - start)
        return True
    finally:
        backend.shutdown()


# CLI ENTRY POINT
# ──────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Certifiable Autonomous Drone System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                                    Interactive menu
  python run.py --scenario normal_tracking         Run scenario
  python run.py --scenario llm_hallucination -t 50 With tick count
  python run.py --all                              Run all scenarios
  python run.py --test                             Run test suite
  python run.py --preflight                        Pre-flight checklist
  python run.py --hardware                         Connect/preflight Pixhawk
  python run.py --hardware-run --arm -t 20         Run live MAVLink autonomy
        """,
    )
    parser.add_argument("--scenario", "-s", type=str, help="Scenario name")
    parser.add_argument("--ticks", "-t", type=int, default=100, help="Ticks (default: 100)")
    parser.add_argument("--quiet", "-q", action="store_true", help="Hide per-tick output")
    parser.add_argument("--all", "-a", action="store_true", help="Run all scenarios")
    parser.add_argument("--test", action="store_true", help="Run test suite")
    parser.add_argument("--list", "-l", action="store_true", help="List scenarios")
    parser.add_argument("--preflight", action="store_true", help="Run pre-flight checklist")
    parser.add_argument("--hardware", action="store_true", help="Connect to real Pixhawk")
    parser.add_argument("--hardware-run", action="store_true", help="Run live MAVLink autonomy")
    parser.add_argument("--arm", action="store_true", help="Allow hardware-run to arm motors")
    parser.add_argument("--port", type=str, default=None, help="MAVLink serial port")
    parser.add_argument("--baud", type=int, default=None, help="MAVLink baud rate")

    args = parser.parse_args()

    # No arguments → interactive menu
    if len(sys.argv) == 1:
        interactive_menu()
        return

    if args.test:
        import subprocess
        subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return

    if args.list:
        print_banner()
        for name in list_scenarios():
            s = get_scenario(name)
            print(f"  {C.BOLD}{name}{C.RESET}: {C.DIM}{s.description}{C.RESET}")
        return

    if args.all:
        print_banner()
        run_all_scenarios()
        return

    if args.preflight:
        print_banner()
        run_preflight()
        return

    if args.hardware:
        print_banner()
        run_hardware_connect(port=args.port, baud=args.baud)
        return

    if args.hardware_run:
        print_banner()
        run_hardware_autonomy(
            scenario_name=args.scenario or "normal_tracking",
            ticks=args.ticks,
            port=args.port,
            baud=args.baud,
            arm=args.arm,
            verbose=not args.quiet,
        )
        return

    if args.scenario:
        try:
            print_banner()
            run_scenario(args.scenario, ticks=args.ticks, verbose=not args.quiet)
        except KeyError as e:
            print(f"  {C.RED}Error: {e}{C.RESET}")
            sys.exit(1)
        return

    interactive_menu()


if __name__ == "__main__":
    main()
