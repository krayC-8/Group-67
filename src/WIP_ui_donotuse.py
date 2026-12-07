"""
Minimal interactive user interface for training and testing models.

This is a simulation: no model is actually trained, loaded or saved. It walks
the user through the whole flow so it can later be connected to the real
pipeline:

    Training: mode -> data file -> output file -> model type -> do_train
    Testing:  mode -> data file -> saved model file          -> do_test

Run directly with ``python src/ui.py``.

New to classes, structs, decorators or abstract methods? Each has a short
"How ... work" note next to the code that uses it:
    classes          - just below the imports
    structs          - above UIMode
    decorators       - above StateOrder.requires
    abstract methods - above BaseInteractiveUserInterface.main
"""
import functools
import sys
from abc import ABC, abstractmethod
from pathlib import Path

# How classes work:
#   - A class is a blueprint. ``class StateOrder: ...`` describes what a
#     state tracker holds and can do; ``InitialStateOrder()`` builds one
#     actual object (an "instance") from it. You can build many instances
#     from one class, each with its own data.
#   - __init__ runs automatically when an instance is built. It sets up the
#     instance's starting data, e.g. BaseInteractiveUserInterface.__init__
#     sets self.mode = None.
#   - ``self`` is the instance a method was called on. ``ui.select_data(p)``
#     runs select_data with self = ui, so ``self.sel_data = pa`` stores the
#     file on that particular ui.
#   - Class attributes (written directly in the class body, like
#     DATA_SUFFIXES) are shared by every instance. Instance attributes
#     (set on self, like self.sel_data) belong to one instance.
#   - Inheritance: ``class BasicTerminalUI(BaseInteractiveUserInterface)``
#     means BasicTerminalUI (the "subclass") gets every method and attribute
#     of BaseInteractiveUserInterface (the "base class") for free, and can add
#     its own or replace ("override") inherited ones. super().__init__() runs
#     the base class's version of a method.
#   - Other markers used in this file:
#       @staticmethod - a method that doesn't use self; it is just a
#                       function kept inside the class because it belongs there.
#       @property     - a method read like a plain attribute, without ():
#                       ``ui.state.current``, not ``ui.state.current()``.
#       _name         - a leading underscore means "internal, used only inside
#                       this class and its subclasses". Python doesn't enforce it.


class UIError(Exception):
    """Raised when a user action is invalid (bad file, bad choice, or wrong UI state)."""


# How structs work (here):
#   - Python has no "struct" keyword. In this file a "struct" is a class used
#     only as a named group of fixed values. UIMode below is one:
#     it holds the constants TRAIN and TEST and has no methods.
#   - You never build an instance of it; you read the values straight off the
#     class: ``UIMode.TRAIN``, ``StateOrder.PROMPT_DATA``.
#   - Why bother instead of typing "TRAIN" directly? Every value is written
#     once, in one place. A typo like UIMode.TRIAN fails loudly with an
#     AttributeError, whereas a typo in a plain string ("TRIAN") would just
#     silently never match.
#   - StateOrder and ModelChoices are struct-like too (they hold the list of
#     states / model names), but they also have methods.


class UIMode:
    """Struct of the available UI modes."""
    TRAIN = "TRAIN"  # Train a new model and save it to an output file.
    TEST = "TEST"    # Evaluate an already saved model file on a data file.
    ALL = (TRAIN, TEST)


class StateOrder:
    """
    Base class for the order the UI moves through its states, plus a tracker
    for the current state.

    Holds every possible UI state as a constant. Subclasses set ORDER, the
    states in the order they are visited:
        InitialStateOrder  - used until a mode is chosen (SETUP -> PROMPT_MODE).
        TrainingStateOrder - training mode.
        TestingStateOrder  - testing mode.
    The UI starts on InitialStateOrder and switches to a mode's order with
    switch_to() once the mode is chosen.

    Also provides the decorators ``requires`` and ``advances`` for UI methods.
    They expect the decorated method's object to keep its order in ``self.state``.
    """
    SETUP = "SETUP"                          # Session is starting.
    PROMPT_MODE = "PROMPT_MODE"              # Waiting for the train/test choice.
    PROMPT_DATA = "PROMPT_DATA"              # Waiting for the input data file.
    PROMPT_OUT = "PROMPT_OUT"                # Train only: waiting for the output file name.
    PROMPT_MODEL = "PROMPT_MODEL"            # Train only: waiting for the model type.
    PROMPT_MODEL_FILE = "PROMPT_MODEL_FILE"  # Test only: waiting for a saved model file.
    PROCESSING = "PROCESSING"                # Running (simulated) training or testing.
    COMPLETE = "COMPLETE"                    # Processing finished.

    ORDER: tuple[str, ...]  # Set by each subclass.

    def __init__(self, pos: int = 0):
        self._pos = pos  # Index of the current state in ORDER.

    @property
    def current(self) -> str:
        """The current state of the UI."""
        return self.ORDER[self._pos]

    def next_state(self) -> str:
        """Move to the next state and return it. Stays on the last state once reached."""
        if self._pos < len(self.ORDER) - 1:
            self._pos += 1
        return self.current

    def equals(self, state: str) -> bool:
        """True if the UI is currently in the given state."""
        return self.current == state

    def require(self, state: str) -> None:
        """Raise UIError unless the UI is currently in the given state."""
        if not self.equals(state):
            raise UIError(f"Action not allowed: the UI is in state {self.current}, not {state}.")

    def switch_to(self, order_cls: type["StateOrder"]) -> "StateOrder":
        """Return a new order of type order_cls at the same position as this one."""
        if order_cls.ORDER[:self._pos + 1] != self.ORDER[:self._pos + 1]:
            raise UIError(f"Cannot switch to {order_cls.__name__} from state {self.current}.")
        return order_cls(self._pos)

    # ---- Decorators for UI methods -------------------------------------------
    # How decorators work:
    #   - A decorator is a function that takes a function and returns a new
    #     function that wraps it, adding behaviour before and/or after it.
    #   - The @ line is shorthand. This:
    #         @StateOrder.advances
    #         def select_data(self, path): ...
    #     is the same as:
    #         def select_data(self, path): ...
    #         select_data = StateOrder.advances(select_data)
    #   - Stacked decorators are applied bottom-up, and their extra behaviour
    #     runs top-down when the method is called. For
    #         @StateOrder.requires(StateOrder.PROMPT_DATA)
    #         @StateOrder.advances
    #         def select_data(self, path): ...
    #     calling ui.select_data(p) does:
    #         1. requires: check the state is PROMPT_DATA, else raise UIError
    #         2. advances: run the real select_data
    #         3. advances: if it didn't raise, move to the next state
    #     i.e. the same as writing, inside select_data:
    #         self.state.require(StateOrder.PROMPT_DATA)
    #         ...the method's own code...
    #         self.state.next_state()
    #   - requires takes an argument (the state), so it has one extra layer:
    #     requires(state) returns the actual decorator, which then wraps the
    #     method. advances takes no argument, so it is the decorator itself.
    #   - Inside each wrapper, ``ui`` is the method's self (the UI object).
    #     That is why the decorators expect it to have a ``state`` attribute.
    #   - functools.wraps copies the original method's name and docstring onto
    #     the wrapper, so help() and error messages still show the real method.
    #   - They are @staticmethod because they don't need a StateOrder instance:
    #     they run when BaseInteractiveUserInterface is defined, before any UI
    #     or state object exists.

    @staticmethod
    def requires(state: str):
        """Decorator: raise UIError unless the UI is in the given state before the method runs."""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(ui, *args, **kwargs):
                ui.state.require(state)
                return func(ui, *args, **kwargs)
            return wrapper
        return decorator

    @staticmethod
    def advances(func):
        """Decorator: move the UI to its next state after the method succeeds.

        If the method raises, the state is not changed.
        """
        @functools.wraps(func)
        def wrapper(ui, *args, **kwargs):
            result = func(ui, *args, **kwargs)
            ui.state.next_state()
            return result
        return wrapper


class InitialStateOrder(StateOrder):
    """State order used before a mode is chosen. Shared start of every mode's order."""
    ORDER = (StateOrder.SETUP, StateOrder.PROMPT_MODE)


class TrainingStateOrder(StateOrder):
    """State order for training mode: asks for an output file and a model type."""
    ORDER = (
        StateOrder.SETUP, StateOrder.PROMPT_MODE,
        StateOrder.PROMPT_DATA, StateOrder.PROMPT_OUT, StateOrder.PROMPT_MODEL,
        StateOrder.PROCESSING, StateOrder.COMPLETE,
    )


class TestingStateOrder(StateOrder):
    """State order for testing mode: asks for a saved model file."""
    ORDER = (
        StateOrder.SETUP, StateOrder.PROMPT_MODE,
        StateOrder.PROMPT_DATA, StateOrder.PROMPT_MODEL_FILE,
        StateOrder.PROCESSING, StateOrder.COMPLETE,
    )


class ModelChoices:
    """Struct of the available ML models. Currently stores only their names."""
    # TODO upgrade to a procedural task
    # where models are discovered, not hardcoded in.
    _MODEL_NAMES: tuple[str, ...] = ("Logistic Regression", "Random Forest", "XG-Boost")

    def get_models_names(self) -> tuple[str, ...]:
        """Names of all available models."""
        return self._MODEL_NAMES

    def get_models(self):
        """The model classes themselves. Not implemented yet."""
        raise NotImplementedError

    def check_choice_isvalid(self, choice: str) -> bool:
        """True if the choice is the name of an available model."""
        return choice in self._MODEL_NAMES

    def make_choice(self, choice: str) -> str:
        """Return the choice if it is a valid model name, else raise UIError."""
        if not self.check_choice_isvalid(choice):
            raise UIError(f"Unknown model: {choice!r}.")
        return choice


class BaseInteractiveUserInterface(ABC):
    """
    Lower-level functionality for the user interface: finding and selecting
    files, selecting models, stepping through the UI states and running the
    backend processing (``do_train``/``do_test``, placeholders for now).

    Each ``select_*``/``specify_*`` method validates the user's choice and only
    then advances the state. Invalid choices raise UIError.

    This is an abstract base class: it cannot be used directly. Subclass it and
    implement the abstract methods ``main``, ``exitfail`` and ``exitsuccess`` to
    build a full user interface (see the notes above those methods).
    """
    DATA_SUFFIXES: tuple[str, ...] = (".csv",)              # Accepted data file types.
    MODEL_SUFFIXES: tuple[str, ...] = (".joblib", ".pkl")   # Accepted saved model file types.
    # Project root (the folder containing src/), so paths work no matter
    # which directory the script is launched from.
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    # State order to switch to for each mode.
    _MODE_ORDERS: dict[str, type[StateOrder]] = {
        UIMode.TRAIN: TrainingStateOrder,
        UIMode.TEST: TestingStateOrder,
    }

    def __init__(self):
        self.default_dir_data = self.PROJECT_ROOT / "data"           # Where data files are listed from.
        self.default_dir_models = self.PROJECT_ROOT / "saved_model"  # Where model files are listed from.
        self.default_out = self.default_dir_models / "model.joblib"  # Default training output file.

        # Current UI state. Starts on InitialStateOrder; select_mode() switches it.
        self.state: StateOrder = InitialStateOrder()
        self.model_choices = ModelChoices()  # Available models.

        # User selections. None until selected.
        self.mode: str | None = None             # UIMode.TRAIN or UIMode.TEST.
        self.sel_data: Path | None = None        # Input data file.
        self.sel_out: Path | None = None         # Train only: output model file.
        # TODO use model class instances instead, not their names.
        self.sel_model: str | None = None        # Train only: model name.
        self.sel_model_file: Path | None = None  # Test only: saved model file.

    # ---- Helpers -------------------------------------------------------------

    @staticmethod
    def _to_path(path: Path | str) -> Path:
        """Convert user input to a Path. Strips whitespace and surrounding quotes."""
        if isinstance(path, Path):
            return path
        if isinstance(path, str):
            text = path.strip().strip('"').strip("'")
            if text:
                return Path(text)
            raise UIError("No path entered.")
        raise UIError(f"Expected a path, got {type(path).__name__}.")

    @staticmethod
    def _list_files(directory: Path, suffixes: tuple[str, ...]) -> tuple[Path, ...]:
        """Sorted files in directory with one of the given suffixes. Empty if the directory can't be read."""
        try:
            return tuple(sorted(
                pa for pa in directory.iterdir()
                if pa.is_file() and pa.suffix.lower() in suffixes
            ))
        except OSError:  # Missing folder, not a folder, or no permission.
            return ()

    @staticmethod
    def _check_file(path: Path, suffixes: tuple[str, ...]) -> None:
        """Raise UIError unless path is an existing file with one of the given suffixes."""
        if not path.is_file():
            raise UIError(f"File not found: {path}")
        if path.suffix.lower() not in suffixes:
            raise UIError(f"Wrong file type {path.suffix!r}; expected one of {', '.join(suffixes)}.")

    # ---- File listings -------------------------------------------------------

    def view_data_choices(self) -> tuple[Path, ...]:
        """List all valid data files in the default data directory."""
        return self._list_files(self.default_dir_data, self.DATA_SUFFIXES)

    def view_model_file_choices(self) -> tuple[Path, ...]:
        """List all saved model files in the default model directory."""
        return self._list_files(self.default_dir_models, self.MODEL_SUFFIXES)

    # ---- User actions --------------------------------------------------------
    # @requires checks the state first; @advances moves to the next state only
    # if the method succeeded.

    @StateOrder.requires(StateOrder.SETUP)
    @StateOrder.advances
    def begin(self) -> None:
        """Start the session."""

    @StateOrder.requires(StateOrder.PROMPT_MODE)
    @StateOrder.advances
    def select_mode(self, mode: str) -> None:
        """Commit user action of choosing training or testing mode."""
        if mode not in self._MODE_ORDERS:
            raise UIError(f"Unknown mode: {mode!r}.")
        self.mode = mode
        self.state = self.state.switch_to(self._MODE_ORDERS[mode])

    @StateOrder.requires(StateOrder.PROMPT_DATA)
    @StateOrder.advances
    def select_data(self, path: Path | str) -> None:
        """Commit user action of selecting the data file."""
        pa = self._to_path(path)
        self._check_file(pa, self.DATA_SUFFIXES)
        self.sel_data = pa

    @StateOrder.requires(StateOrder.PROMPT_OUT)
    @StateOrder.advances
    def specify_out(self, path: Path | str) -> None:
        """Commit user action of naming the output file (training only)."""
        pa = self._to_path(path)
        # The output file doesn't exist yet, so check its folder instead.
        if not pa.parent.is_dir():
            raise UIError(f"Folder does not exist: {pa.parent}")
        if pa.is_dir():
            raise UIError(f"That is a folder, not a file name: {pa}")
        self.sel_out = pa

    @StateOrder.requires(StateOrder.PROMPT_OUT)
    @StateOrder.advances
    def specify_out_is_default(self) -> None:
        """Commit user action of using the default output file (training only)."""
        self.sel_out = self.default_out

    @StateOrder.requires(StateOrder.PROMPT_MODEL)
    @StateOrder.advances
    def select_model(self, model: str) -> None:
        """Commit user action of selecting the model type (training only)."""
        self.sel_model = self.model_choices.make_choice(model)

    @StateOrder.requires(StateOrder.PROMPT_MODEL_FILE)
    @StateOrder.advances
    def select_model_file(self, path: Path | str) -> None:
        """Commit user action of selecting a saved model file (testing only)."""
        pa = self._to_path(path)
        self._check_file(pa, self.MODEL_SUFFIXES)
        self.sel_model_file = pa

    # ---- Processing (backend) ------------------------------------------------
    # Placeholders for the real training/testing code: they only print the mode
    # and the model used. A UI wraps them (e.g. BasicTerminalUI.ui_do_train).

    @StateOrder.requires(StateOrder.PROCESSING)
    @StateOrder.advances
    def do_train(self) -> None:
        """Train the selected model on the selected data (placeholder)."""
        if self.mode != UIMode.TRAIN:
            raise UIError("do_train needs training mode.")
        print(f"Mode: {UIMode.TRAIN} | Model: {self.sel_model}")

    @StateOrder.requires(StateOrder.PROCESSING)
    @StateOrder.advances
    def do_test(self) -> None:
        """Test the selected model file on the selected data (placeholder)."""
        if self.mode != UIMode.TEST:
            raise UIError("do_test needs testing mode.")
        print(f"Mode: {UIMode.TEST} | Model: {self.sel_model_file.name}")

    # ---- To be implemented by subclasses -------------------------------------
    # How abstract methods work:
    #   - This class inherits from ABC, and the methods below are marked with
    #     @abstractmethod. Together these make them a checklist: every subclass
    #     MUST define its own method with the same name.
    #   - The check happens when an object is created, not when the method is
    #     called. If a subclass is missing one, creating it fails straight away,
    #     e.g. a subclass "Half" that only defines main:
    #         Half()  ->  TypeError: Can't instantiate abstract class Half without
    #                     an implementation for abstract methods ...
    #     (This also means the baseclass itself can never be
    #     created; it is only a base to inherit from.)

    @abstractmethod
    def main(self) -> None:
        """Run the whole interactive session."""

    @abstractmethod
    def exitfail(self, ptxt: str = "", code: int = 2) -> None:
        """Exit and indicate a failure."""

    @abstractmethod
    def exitsuccess(self, ptxt: str = "", code: int = 0) -> None:
        """Exit after a successful session."""


class BasicTerminalUI(BaseInteractiveUserInterface):
    """Basic terminal-based user interface. Use to train and test models."""
    # ---- Output helpers ------------------------------------------------------

    @staticmethod
    def _print_hsep() -> None:
        """Print a horizontal separator."""
        print("========")

    @staticmethod
    def _print_choices(header: str, items) -> None:
        """Print a numbered table of choices (Paths are shown by file name)."""
        print(f"No. | {header}")
        for i, item in enumerate(items):
            print(f"{i:<4}| {item.name if isinstance(item, Path) else item}")

    @staticmethod
    def _ask(*lines: str) -> str:
        """Print the prompt lines and return the user's stripped answer."""
        for line in lines:
            print(line)
        return input(">>> ").strip()

    @staticmethod
    def _pick(choices: tuple, resp: str):
        """Return choices[resp] if resp is a valid No., else None."""
        if resp.isdigit() and int(resp) < len(choices):
            return choices[int(resp)]
        return None

    # ---- Session -------------------------------------------------------------

    def main(self) -> None:
        """Run the session from mode selection to the result summary."""
        print("Starting Interactive Session (Ctrl+C to quit):")
        try:
            self.begin()
            self.ui_prompt_mode()
            self.ui_prompt_data()
            if self.mode == UIMode.TRAIN:
                self.ui_prompt_out()
                self.ui_prompt_model()
                self.ui_display_selection()
                self.ui_do_train()
            else:
                self.ui_prompt_model_file()
                self.ui_display_selection()
                self.ui_do_test()
        except (KeyboardInterrupt, EOFError):
            self.exitfail("\nManual exit.")
        except UIError as e:
            self.exitfail(f"Error: {e}")
        except Exception as e:  # Last resort, so the user sees a message instead of a traceback.
            self.exitfail(f"Unexpected error: {type(e).__name__}: {e}")
        self.exitsuccess("Done.")

    def exitfail(self, ptxt: str = "", code: int = 2) -> None:
        """Print a message and exit with a failure code."""
        if ptxt:
            print(ptxt)
        sys.exit(code)

    def exitsuccess(self, ptxt: str = "", code: int = 0) -> None:
        """Print a message and exit with a success code."""
        if ptxt:
            print(ptxt)
        sys.exit(code)

    # ---- Prompts (each raises UIError on invalid input) ----------------------

    def ui_prompt_mode(self) -> None:
        """Ask whether to train or test."""
        self._print_hsep()
        resp = self._ask("Choose a mode:", "0   | Train a new model", "1   | Test a saved model")
        mode = self._pick(UIMode.ALL, resp)
        if mode is None:
            raise UIError("Type 0 or 1.")
        self.select_mode(mode)

    def ui_prompt_data(self) -> None:
        """Ask for the input data file, by No. or by path."""
        self._print_hsep()
        choices = self.view_data_choices()
        if choices:
            self._print_choices("Data file", choices)
            resp = self._ask("Select the input data by typing the No. or a file path.")
        else:
            resp = self._ask(f"No data files found in {self.default_dir_data}. Type a file path.")
        self.select_data(self._pick(choices, resp) or resp)

    def ui_prompt_out(self) -> None:
        """Ask for the output file name (training only)."""
        self._print_hsep()
        resp = self._ask("Name your output file.",
                         f"Type 'd' to use the default: {self.default_out}")
        if resp.lower() == "d":
            self.specify_out_is_default()
        else:
            self.specify_out(resp)

    def ui_prompt_model(self) -> None:
        """Ask for the model type (training only)."""
        self._print_hsep()
        names = self.model_choices.get_models_names()
        self._print_choices("Model", names)
        model = self._pick(names, self._ask("Select a model by typing the No."))
        if model is None:
            raise UIError("Invalid selection entered.")
        self.select_model(model)

    def ui_prompt_model_file(self) -> None:
        """Ask for the saved model file, by No. or by path (testing only)."""
        self._print_hsep()
        choices = self.view_model_file_choices()
        if choices:
            self._print_choices("Model file", choices)
            resp = self._ask("Select the model file by typing the No. or a file path.")
        else:
            resp = self._ask(f"No model files found in {self.default_dir_models}. Type a file path.")
        self.select_model_file(self._pick(choices, resp) or resp)

    # ---- Displays ------------------------------------------------------------

    def ui_display_selection(self) -> None:
        """Print what the user selected."""
        self._print_hsep()
        print("Mode:       |", self.mode)
        print("Data:       |", self.sel_data.resolve())
        if self.mode == UIMode.TRAIN:
            print("Model:      |", self.sel_model)
            print("Output:     |", self.sel_out.resolve())
        else:
            print("Model file: |", self.sel_model_file.resolve())

    # ---- Processing ----------------------------------------------------------

    def ui_do_train(self) -> None:
        """Run the backend training (do_train) and show it in the terminal."""
        self._print_hsep()
        print("Training...")
        self.do_train()
        print("Training finished.")
        self._print_hsep()

    def ui_do_test(self) -> None:
        """Run the backend testing (do_test) and show it in the terminal."""
        self._print_hsep()
        print("Testing...")
        self.do_test()
        print("Testing finished.")
        self._print_hsep()


if __name__ == "__main__":
    BasicTerminalUI().main()
