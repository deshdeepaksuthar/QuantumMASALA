# a common interface for ion dynamics: relaxation, md
# or should this be a function?


class ions:
    crystal = None
    scf = None # scf function
    force
    calculation: str
    method : str

    def compute_force(self):
        pass
    def compute_dispacement(self):
        pass
    def compute_en_force(self):
        pass
