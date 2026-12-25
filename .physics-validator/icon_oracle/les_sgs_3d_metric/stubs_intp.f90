! ICON's mo_intp only re-exports; the real one also pulls the vector interpolation module.
MODULE mo_intp
  USE mo_icon_interpolation_scalar, ONLY: cells2verts_scalar, cells2edges_scalar, edges2cells_scalar
  IMPLICIT NONE
  PUBLIC
END MODULE mo_intp
