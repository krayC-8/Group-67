from pathlib import Path
from abc import ABC, abstractmethod
# Use ABCs to ensure all @abstractmethods are completed before it can be used. 
# as a safety measure
# 
class InteractiveUserInterfaceState():
    __STATE_CHOICES = ("SETUP", "PROMPT_DATA", "PROMPT_OUT", "PROMPT_MODEL", "PROCESSING", "COMPLETE", )
    def __init__(self):
        self.pos = 0
    def state(self):
        """The current state of the User Interface."""
        return self.__STATE_CHOICES[self.pos]
    @property
    def _maxpos(self) -> int:
        return len(self.__STATE_CHOICES) - 1
    def next_state(self) -> str:
        """Iterate to the next state of the User Interface."""
        if self.pos == self._maxpos: return self.state()
        else:
            self.pos += 1
            return self.state()

    def equals(self, state:str) -> bool:
        if state == self.state(): return True
        else: return False

class ModelChoices():
    # TODO upgrade to a procedural task
    # where models are discovered, not hardcoded in. 
    __MODEL_CHOICES_NAMES = ("Logistic Regression", "Random Forest", "XG-Boost",)
    def get_models_names(self) -> tuple[str, ...]:
        return self.__MODEL_CHOICES_NAMES
    def get_models(self):
        raise NotImplementedError
    def check_choice_isvalid(self, choice:str):
        if choice in self.__MODEL_CHOICES_NAMES:
            return True
        else: return False
    def make_choice(self, choice:str):
        if self.check_choice_isvalid(choice):
            return choice

class BaseInteractiveUserInterface(ABC):
    """
    Lower-level functionality for the User Interface. 
    Subclass this class to fully implement a User Interface.

    Uses struct classes, defined above.
    """
    # NOTE: attributes the subclasses need use a single underscore.
    # A double underscore triggers name mangling (self.__x becomes
    # self._ClassName__x), so subclasses could not see them.
    __PATH_CHECK_SUFFIX:tuple[str, ...] = ('.csv', )
    # Project root (the folder containing src/), so paths work no matter
    # which directory the script is launched from.
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    def __init__(self):
        self._DEFAULT_DIR_DATA = self._PROJECT_ROOT / "data"
        self._DEFAULT_SEL_OUT = self._PROJECT_ROOT / "saved_model"
        self._SEL_OUT :Path|None = None
        self._SEL_DATA:Path|None = None
        # TODO use model class instances instead, not their names.
        self._SEL_MODEL:str|None = None
        self.state = InteractiveUserInterfaceState()
        self._model_choices = ModelChoices()

    @property
    def _DIR_DATA(self) -> Path|None:
        if isinstance(self._SEL_DATA, Path):
            return self._SEL_DATA.parent
        else: return None

    @property
    def _DIR_OUT(self) -> Path|None:
        if isinstance(self._SEL_OUT, Path):
            return self._SEL_OUT.parent
        else: return None

    @staticmethod
    def _path_is_valid(path) -> bool:
        if not isinstance(path, Path): return False
        if not path.exists(): return False
        else: return True

    def view_data_choices(self) -> tuple[Path, ...]:
        """List all valid data files in the application directory."""
        return tuple(sorted(
            pa 
            for pa in self._DEFAULT_DIR_DATA.iterdir()
            if pa.is_file() and pa.suffix.lower()
            in self.__PATH_CHECK_SUFFIX
        ))

    def select_data(self, path:Path|str):
        """Commit user action of selecting the data file."""
        assert self.state.equals("PROMPT_DATA")
        if isinstance(path, str): 
            pa = Path(path)
        elif isinstance(path, Path): 
            pa = path
        if self._path_is_valid(pa) and pa.suffix.lower() in self.__PATH_CHECK_SUFFIX:
            self._SEL_DATA = pa
        else: self.exitfail("File not found.")
        self.state.next_state()

    def specify_out(self, path:Path|str):
        """Commit user action naming the output file."""
        assert self.state.equals("PROMPT_OUT")
        if isinstance(path, str): 
            pa = Path(path)
        elif isinstance(path, Path): 
            pa = path
        # The output file doesn't exist yet, so check its folder instead.
        if self._path_is_valid(pa.parent):
            self._SEL_OUT = pa
        else: self.exitfail("Invalid File Name.")
        self.state.next_state()

    def specify_out_is_default(self,):
        assert self.state.equals("PROMPT_OUT")
        self._SEL_OUT = self._DEFAULT_SEL_OUT
        self.state.next_state()

    def select_model(self, model:str):
        """Commit user action selecting the model."""
        assert self.state.equals("PROMPT_MODEL")
        self._SEL_MODEL = self._model_choices.make_choice(model)
        self.state.next_state()
    
    # Methods to be implemented;
    @abstractmethod
    def main(self):
        pass

    @abstractmethod
    def exitfail(self):
        pass

    @abstractmethod
    def exitsuccess(self):
        pass

class DemoTerminalUI(BaseInteractiveUserInterface):
    """Railroad Experience."""
    pass

class BasicTerminalUI(BaseInteractiveUserInterface):
    """Basic terminal-based user interface. Use to train and test models."""
    def __init__(self):
        super().__init__()
        
    def _print_hsep(self):
        """Print a horizontal seperator."""
        print("======")

    def _format_file_choices(self, list):
        print("No. | Filename")
        for i, pa in enumerate(list):
            print(f"{i:<{4}}| {pa.name}")

    def _format_model_choices(self, list):
        print("No. | Model Name")
        for i, name in enumerate(list):
            print(f"{i:<{4}}| {name}")

    def main(self):
        # "SETUP", "PROMPT_DATA", "PROMPT_OUT", "PROMPT_MODEL", "PROCESSING", "COMPLETE", 
        print("Starting Interactive Session:")
        self.state.next_state()
        # Check if there are models to use. 
        if not self._model_choices.get_models_names():
            self.exitfail("Exiting: No models available.")
        # Order must match the state order: PROMPT_DATA -> PROMPT_OUT -> PROMPT_MODEL
        
        try:
            self.ui_prompt_data()
            self.ui_prompt_out()
            self.ui_prompt_model()
            self.ui_display_selection()
        except KeyboardInterrupt as e:
            self.exitfail("Manual Exit;\n", e)
        self.exitsuccess()

    def exitfail(self, ptxt="", code=2):
        """Exit and indicate a failure."""
        if ptxt: print(ptxt)
        exit(code)

    def exitsuccess(self, ptxt="", code=0):
        """Exit, when the process succeeded."""
        if ptxt: print(ptxt)
        exit(code)

    def ui_prompt_data(self, ):
        cache_file_choices = self.view_data_choices()
        if cache_file_choices:
            self._format_file_choices(cache_file_choices)
            print("Select a file to be the input data.")
            print("by typing the No. or by typing the filepath.")
        else:
            print("")
        resp = input(">>>")
        if resp.isnumeric() and 0 <= int(resp) < len(cache_file_choices):
            # check if the directory changed since input.
            path = cache_file_choices[int(resp)]
            if not path.exists():
                self.exitfail("The file was deleted or moved since the directory was last accessed.")
        else:
            path = Path(resp)
        self.select_data(path)
        return

    def ui_prompt_out(self, ):
        print("Name your output file.")
        print("Press 'd' to use the default filename instead: '", self._DEFAULT_SEL_OUT.name, "'")
        resp = input(">>>")
        if resp == "d":
            self.specify_out_is_default()
        else:
            self.specify_out(Path(resp))
        return

    def ui_prompt_model(self, ):
        print("Select a model.")
        names = self._model_choices.get_models_names()
        self._format_model_choices(names)
        print("Select a model by typing the No.")
        resp = input(">>>")
        if resp.isnumeric() and 0 <= int(resp) < len(names):
            self.select_model(names[int(resp)])
        else:
            self.exitfail(ptxt="Invalid selection entered.")
        return

    def ui_display_selection(self, ):
        print("Data:   |", self._SEL_DATA.resolve())
        print("Model:  |", self._SEL_MODEL)
        print("Output: |", self._SEL_OUT.resolve())
        



            
        
            

        


                




