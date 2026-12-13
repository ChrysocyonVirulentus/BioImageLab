"""
    Detectar y corregir píxeles con valores anómalos constantes
    - intensidad muy alta, estables en T/Z y no correlacionan espacialmente

    Métodos : mediana local, mapas de defectos, detección temporal
    Usar cuando hubo larga exposición

    Corrección de artefactos sencilla, sin modelado: el píxel anómalo se reemplaza por la mediana de su vecindad.
"""
from bioimagelab.nucleo.Registro_Metodos import registrar_en
from bioimagelab.metodos.corrector.artefactos._comun import CorrectorPixelesAnomalos


@registrar_en("correccion", aplicacion_por_defecto="global")
class HotPixels(CorrectorPixelesAnomalos):
    """
        Corrección de píxeles CALIENTES: píxeles del sensor con intensidad anormalmente alta, típicos de exposiciones
        largas o detectores sin enfriar. Se reconocen porque son mucho más brillantes que su vecindad (modo
        'mediana_local'), y los verdaderamente defectuosos lo son en TODOS los cuadros (modo 'temporal').

        Métodos:
            - 'mediana_local': cada píxel que supera a la mediana de su ventana en `umbral_sigma` desviaciones robustas
            - 'temporal': solo los que cumplen ese criterio en una fracción `persistencia` de los cuadros T/Z
            - mapa de defectos: `mapa_defectos` (0/1) dado por el fabricante o por una calibración en oscuridad

        Ventajas:
            - No toca el resto de la imagen, - el modo temporal no confunde señal brillante aislada con un defecto
        Desventajas:
            - Una partícula brillante de 1 px real también se corrige (use 'temporal' si hay un volumen)
            - El modo temporal necesita el volumen [T,Z,Y,X]: se aplica con tipo_aplicacion global (el valor por defecto)

        Usos típicos:
            - Imágenes de larga exposición, fluorescencia débil, cámaras sin enfriar
    """
    nombre = "hot_pixels"
    signo = 1
