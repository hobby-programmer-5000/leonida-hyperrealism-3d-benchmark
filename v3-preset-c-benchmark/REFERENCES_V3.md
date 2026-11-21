# Leonida V3 — Verified Academic Graphics & Real-Time PBR Reference Registry

All rendering equations, skin scattering LUTs, hair lobe models, normal-blending operators, fabric microfacet BRDFs, and ambient occlusion passes implemented across V3 Benchmark Tracks MUST ground strictly in the peer-reviewed literature and canonical graphics specifications verified below (2× fact-checked via live web search and `ref-fact-checker` Tier 1 Crossref/DOI audit).

---

## 1. Core Rendering Techniques Mapped to Verified Literature

1. **Physically-Based Human Hair Scattering (`R` + `TT` + `TRT` Lobes):** Real-time hair specular and backlighting use the longitudinal/azimuthal scattering framework of Marschner et al. (2003) and the artist-friendly energy-conserving absorption parameterization of Chiang et al. (2016) instead of naive Phong/Kajiya-Kay highlights.
2. **Real-Time Human Skin Subsurface Scattering (SSS):** Skin diffuse wrap and pore-level chroma bleeding follow the curvature-indexed Pre-Integrated Skin Shading LUT of Penner & Borshukov (2011/2018), complemented by screen-space/separable multi-Gaussian kernel concepts from Jimenez et al. (2015).
3. **Micro-Detail Normal Blending (Pores, Leather Pebble, Denim Twill):** High-frequency micro-normal maps combine with base surface normals via Reoriented Normal Mapping (RNM) rather than naive linear addition (Barré-Brisebois & Hill, 2012).
4. **Energy-Conserving Rough Specular (Leather, Skin Oil Lobe, Metals):** Grazing-angle energy loss on rough GGX surfaces is compensated using the Smith multiple-scattering microfacet formulation of Heitz et al. (2016).
5. **Physically-Based Contact Shadowing & Multi-Bounce Indirect Occlusion:** Screen-space contact occlusion uses Ground Truth Ambient Occlusion (GTAO) with multi-bounce albedo-tinted interreflection and Ground Truth Specular Occlusion (GTSO) (Jimenez et al., 2016).
6. **Microfiber Cloth & Ribbed Cotton Grazing Sheen:** Denim twill and ribbed cotton tank fabrics apply the cylindrical-microfiber `D_Charlie` sheen BRDF with energy-conserving layering (Conty Estevez & Kulla, 2017).

---

## References

Barré-Brisebois, C., & Hill, S. (2012). *Blending in detail*. Self Shadow. https://blog.selfshadow.com/publications/blending-in-detail/

Chiang, M. J.-Y., Bitterli, B., Tappan, C., & Burley, B. (2016). A practical and controllable hair and fur model for production path tracing. *Computer Graphics Forum*, 35(2), 275–283. https://doi.org/10.1111/cgf.12830

Conty Estevez, A., & Kulla, C. (2017). *Production friendly microfacet sheen BRDF* [Course notes, Physically Based Shading in Theory and Practice, SIGGRAPH 2017]. Sony Pictures Imageworks / Self Shadow. https://blog.selfshadow.com/publications/s2017-shading-course/imageworks/s2017_pbs_imageworks_sheen.pdf

Heitz, E., Hanika, J., d'Eon, E., & Dachsbacher, C. (2016). Multiple-scattering microfacet BSDFs with the Smith model. *ACM Transactions on Graphics*, 35(4), 1–14. https://doi.org/10.1145/2897824.2925943

Jimenez, J., Wu, X.-C., Pesce, A., & Jarabo, A. (2016). *Practical realtime strategies for accurate indirect occlusion* [Course notes, Physically Based Shading in Theory and Practice, SIGGRAPH 2016]. Activision Blizzard. https://www.activision.com/cdn/research/Practical_Real_Time_Strategies_for_Accurate_Indirect_Occlusion_NEW%20VERSION_COLOR.pdf

Jimenez, J., Zsolnai, K., Jarabo, A., Freude, C., Auzinger, T., Wu, X.-C., von der Pahlen, J., Wimmer, M., & Gutierrez, D. (2015). Separable subsurface scattering. *Computer Graphics Forum*, 34(6), 188–197. https://doi.org/10.1111/cgf.12529

Marschner, S. R., Jensen, H. W., Cammarano, M., Worley, S., & Hanrahan, P. (2003). Light scattering from human hair fibers. *ACM Transactions on Graphics*, 22(3), 780–791. https://doi.org/10.1145/882262.882345

Penner, E., & Borshukov, G. (2018). Pre-integrated skin shading. In W. Engel (Ed.), *GPU Pro 360 guide to rendering* (Originally published in *GPU Pro 2*, 2011, ISBN 978-1-56881-718-7). CRC Press. https://doi.org/10.1201/9781351261524-5
