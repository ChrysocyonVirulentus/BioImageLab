import numpy as np, pytest
from bioimagelab.nucleo.Registro_Metodos import cargar_metodos, registro_metodos
from bioimagelab.nucleo.Tipos_Dato import BioImagenData


@pytest.fixture(scope="session")
def registro():
    cargar_metodos()
    return registro_metodos


@pytest.fixture
def imagen():
    """Imagen sintética [T=1,Z=2,C=2,32,32] uint16: un disco brillante sobre fondo con ruido."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:32, :32]
    disco = ((yy - 16) ** 2 + (xx - 16) ** 2 < 100) * 3000
    base = rng.integers(0, 200, (1, 2, 2, 32, 32)) + disco
    return BioImagenData.desde_array(base.astype(np.uint16))
