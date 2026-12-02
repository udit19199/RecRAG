Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=04eedd5cf1672580 ===
Gold sentences and facts:
Sentence 0: The uvea is the vascular middle layer of the eye . It is traditionally divided into three areas , from front to back , the :
  Fact 0.0: The uvea is the vascular middle layer of the eye.
  Fact 0.1: The uvea is traditionally divided into three areas.
  Fact 0.2: The three areas of the uvea are divided from front to back.

Retrieved items:
<item 1>
Retina
The optics of the eye create a focused two - dimentional image of the visual world on the retina , which translates that image into electrical neural impulses
to the brain to create visual perception , the retina serving much the same function as film or a CCD in a camera . The retina consists of several layers of
neurons interconnected by synapses . The neural retina refers to the three layers of neural cells ( photo receptor cells , bipolar cells , and ganglion cells )
within the retina , which in its entirety comprises ten distinct layers , including an outer layer of pigmented epithelial cells . The only neural cells that
are directly sensitive to light are the photoreceptor cells , which are of two types : rods and cones . Rods function mainly in dim light and provide black -
and - white vision while cones are responsible for the perception of colour . A third type of photoreceptor , the photosensitive ganglion cells , is important
for entrainment and reflexive responses to the brightness of light . Light striking the retina initiates a cascade of chemical and electrical events that
ultimately trigger nerve impulses that are sent to various visual centres of the brain through the fibres of the optic nerve .
</item 1>

<item 2>
Retina
These nutrients include glucose , fatty acids , and retinal . The mammalian photoreceptor amplification process uses large quantities energy for vision in
photopic conditions ( requiring less under scotopic conditions ) and , thus , requires the large supply nutrients supplied by the blood vessels in the choroid ,
which lies beyond the RPE . The choroid supplies about 75 % of these nutrients to the retina and the retinal vasculature only 25 % . When light strikes 11 - cis
- retinal ( in the disks in the rods and cones ) , 11 - cis - retinal changes to all - trans - retinal which then triggers changes in the opsins . Now , the
outer segments do not regenerate the retinal back into the cis - form once it has been changed by light . Instead the retinal is pumped out to the surrounding
RPE where it is regenerated and transported back into the outer segments of the photoreceptors . This recycling function of the RPE protects the photoreceptors
against photo - oxidative damage and allows the photoreceptor cells to have decades - long useful lives .
</item 2>

<item 3>
Retina
In addition , the eye and the visual system can be routinely and easily monitored for visual function and retinal structural changes after injections with
noninvasive advanced technology , such as visual acuities , contrast sensitivity , fundus auto - fluorescence ( FAF ) , dark - adapted visual thresholds ,
vascular diameters , pupillometry , electroretinography ( ERG ) , multifocal ERG and optical coherence tomography ( OCT ) . This strategy is effective against a
number of retinal diseases that have been studied , including neovascular diseases that are features of age - related macular degeneration , diabetic
retinopathy and retinopathy of prematurity . Since the regulation of vascularization in the mature retina involves a balance between endogenous positive growth
factors , such as vascular endothelial growth factor ( VEGF ) and inhibitors of angiogenesis , such as pigment epithelium - derived factor ( PEDF ) , rAAV -
mediated expression of PEDF , angiostatin , and the soluble VEGF receptor sFlt - 1 , which are all antiangiogenic proteins , have been shown to reduce aberrant
vessel formation in animal models .
</item 3>

<item 4>
Uvea
uva , grape ) , also called the uveal layer , uveal coat , uveal tract , or vascular tunic , is the pigmented middle of the three concentric layers that make up
an eye . The name is possibly a reference to its reddish - blue or almost black colour , wrinkled appearance and grape - like size and shape when stripped
intact from a cadaveric eye . Its use as a technical term in anatomy and ophthalmology is relatively modern . Contents ( hide ) 1 Structure 1.1 Regions 2
Function 3 Pharmacology 4 Immunology 5 Clinical significance 6 References 7 External links Structure ( edit ) Regions ( edit ) The uvea is the vascular middle
layer of the eye . It is traditionally divided into three areas , from front to back , the : Iris Ciliary body Choroid Function ( edit ) The prime functions of
the uveal tract as a unit are : Nutrition and gas exchange : uveal vessels directly perfuse the ciliary body and iris , to support their metabolic needs , and
indirectly supply diffusible nutrients to the outer retina , sclera , and lens , which lack any intrinsic blood supply .
</item 4>

<item 5>
Retina
At each synaptic stage there are also laterally connecting horizontal and amacrine cells . The optic nerve is a central tract of many axons of ganglion cells
connecting primarily to the lateral geniculate body , a visual relay station in the diencephalon ( the rear of the forebrain ) . It also projects to the
superior colliculus , the suprachiasmatic nucleus , and the nucleus of the optic tract . It passes through the other layers , creating the optic disc in
primates . Additional structures , not directly associated with vision , are found as outgrowths of the retina in some vertebrate groups . In birds , the pecten
is a vascular structure of complex shape that projects from the retina into the vitreous humour ; it supplies oxygen and nutrients to the eye , and may also aid
in vision . Reptiles have a similar , but much simpler , structure . In adult humans , the entire retina is approximately 72 % of a sphere about 22 mm in
diameter . The entire retina contains about 7 million cones and 75 to 150 million rods .
</item 5>

<item 6>
Retina
The neuropil layers are the outer plexiform layer and the inner plexiform layer . In the outer neuropil layer , the rods and cones connect to the vertically
running bipolar cells , and the horizontally oriented horizontal cells connect to ganglion cells . The central retina predominantly contains cones , while the
peripheral retina predominantly contains rods . In total , there are about seven million cones and a hundred million rods . At the centre of the macula is the
foveal pit where the cones are narrow and long , and , arranged in a hexagonal mosaic , the most dense . At the foveal pit the other retinal layers are
displaced , before building up along the foveal slope until the rim of the fovea , or parafovea , is reached , which is the thickest portion of the retina . The
macula has a yellow pigmentation , from screening pigments , and is known as the macula lutea . The area directly surrounding the fovea has the highest density
of rods converging on single bipolar cells . Since its cones have a much lesser convergence of signals , the fovea allows for the sharpest vision the eye can
attain .
</item 6>

<item 7>
Retina
In section , the retina is no more than 0.5 mm thick . It has three layers of nerve cells and two of synapses , including the unique ribbon synapse . The optic
nerve carries the ganglion cell axons to the brain , and the blood vessels that supply the retina . The ganglion cells lie innermost in the eye while the
photoreceptive cells lie beyond . Because of this counter-intuitive arrangement , light must first pass through and around the ganglion cells and through the
thickness of the retina , ( including its capillary vessels , not shown ) before reaching the rods and cones . Light is absorbed by the retinal pigment
epithelium or the choroid ( both of which are opaque ) . The white blood cells in the capillaries in front of the photoreceptors can be perceived as tiny bright
moving dots when looking into blue light . This is known as the blue field entoptic phenomenon ( or Scheerer 's phenomenon ) . Between the ganglion cell layer
and the rods and cones there are two layers of neuropils where synaptic contacts are made . The neuropil layers are the outer plexiform layer and the inner
plexiform layer .
</item 7>

<item 8>
Retina
( Based on a drawing by Ramón y Cajal , 1911 . ) Illustration of the distribution of cone cells in the fovea of an individual with normal color vision ( left )
, and a color blind ( protanopic ) retina . Note that the center of the fovea holds very few blue - sensitive cones . Distribution of rods and cones along a
line passing through the fovea and the blind spot of a human eye The vertebrate retina has ten distinct layers . From closest to farthest from the vitreous body
: Inner limiting membrane -- basement membrane elaborated by Müller cells . Nerve fibre layer -- axons of the ganglion cell nuclei ( note that a thin layer of
Müller cell footplates exists between this layer and the inner limiting membrane ) . Ganglion cell layer -- contains nuclei of ganglion cells , the axons of
which become the optic nerve fibres for messages and some displaced amacrine cells . Inner plexiform layer -- contains the synapse between the bipolar cell
axons and the dendrites of the ganglion and amacrine cells .
</item 8>

<item 9>
Retina
The optic disc is at right , and the macula lutea is near the centre . The retina is stratified into distinct layers , each containing specific cell types or
cellular compartments that have metabolisms with different nutritional requirements . To satisfy these requirements , the ophthalmic artery bifurcates and
supplies the retina via two distinct vascular networks : the choroidal network , which supplies the choroid and the outer retina , and the retinal network ,
which supplies the retina 's inner layer . Circulatory mechanisms ( edit ) At first glance , one may think that the vertebrate retina is `` wired wrongly '' or
`` badly designed '' ; but in fact , the retina could not function if it were not inverted . The photoreceptor layer must be embedded in the retinal pigment
epithelium ( RPE ) , which performs at least seven vital functions , one of the most obvious being to supply oxygen and other necessary nutrients needed for the
photoreceptors to function . These nutrients include glucose , fatty acids , and retinal .
</item 9>

<item 10>
Evolution of the eye
( These may happen before or after crystal deposition , or not at all . ) Separation of the forward layer again forms a humour , the aqueous humour . This
increases refractive power and again eases circulatory problems . Formation of a nontransparent ring allows more blood vessels , more circulation , and larger
eye sizes . This flap around the perimeter of the lens also masks optical imperfections , which are more common at lens edges . The need to mask lens
imperfections gradually increases with lens curvature and power , overall lens and eye size , and the resolution and aperture needs of the organism , driven by
hunting or survival requirements . This type is now functionally identical to the eye of most vertebrates , including humans . Indeed , `` the basic pattern of
all vertebrate eyes is similar . '' Other developments ( edit ) Color vision ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2016 ) ( Learn how and when to
remove this template message ) Five classes of visual opsins are found in vertebrates .
</item 10>

<item 11>
Uvea
Uvea - wikipedia Uvea Jump to : navigation , search For the Pacific island and chiefdom in Wallis and Futuna , see Wallis ( island ) and Uvea ( Wallis and
Futuna ) . For the Pacific commune and island in New Caledonia , see Ouvéa and Ouvéa Island . This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( February 2014 ) ( Learn how and when to
remove this template message ) Uvea Horizontal section of the eyeball . The constituents of the uvea follow : iris labeled at top , ciliary body labeled at
upper right , and choroid labeled at center right . ) Details Identifiers Latin tunica vasculosa bulbi MeSH D014602 TA A15. 2.03. 001 FMA 58103 Anatomical
terminology ( edit on Wikidata ) The uvea ( / ˈjuːvɪə / ) ( Lat .
</item 11>

<item 12>
Retina
The layers and anatomical correlation are as follows : OCT scan of the macular area of a retina at 800 nm , axial resolution 3 μm From innermost to outermost ,
the layers identifiable by OCT are as follows : # OCT Layer / Conventional Label Anatomical Correlate Reflectivity on OCT Specific anatomical boundaries ?
Additional references Posterior cortical vitreous Posterior cortical vitreous Hyper - reflective Yes Preretinal space In eyes where the vitreous has fully or
partially detached from the retina , this is the space created between the posterior cortical vitreous face and the internal limiting membrane of the retina .
Hypo - reflective Internal limiting membrane ( ILM ) Formed by Müller cell endfeet ( unclear if it can be observed on OCT ) Hyper - reflective No Nerve fiber
layer ( NFL ) Ganglion cell axons travelling towards the optic nerve Ganglion cell layer ( GCL ) Ganglion cell bodies ( and some displaced amacrine cells ) Hypo
- reflective 5 Inner plexiform layer ( IPL ) Synapses between bipolar , amacrine and ganglion cells Hyper - reflective 6 Inner nuclear layer ( INL ) a )
Horizontal ,
</item 12>

<item 13>
Evolution of the eye
In both vertebrates and octopodes , 1 represents the retina , 2 represents the nerve fibers , and 3 represents the optic nerve . Main article : Evolutionary
baggage The eyes of many animals record their evolutionary history in their contemporary anatomy . The vertebrate eye , for instance , is built `` backwards and
upside down '' , requiring `` photons of light to travel through the cornea , lens , aqueous fluid , blood vessels , ganglion cells , amacrine cells ,
horizontal cells , and bipolar cells before they reach the light - sensitive rods and cones that transduce the light signal into neural impulses , which are
then sent to the visual cortex at the back of the brain for processing into meaningful patterns . '' While such a construct has some drawbacks , it also allows
the outer retina of the vertebrates to sustain higher metabolic activities as compared to the non-inverted design . It also allowed for the evolution of the
choroid layer , including the retinal pigment epithelial ( RPE ) cells , which play an important role in protecting the photoreceptive cells from photo -
oxidative damage .
</item 13>

<item 14>
Uvea
com ( hide ) Anatomy of the globe of the human eye Fibrous tunic ( outer ) Sclera Episcleral layer Schlemm 's canal Trabecular meshwork Cornea Limbus layers
Epithelium Bowman 's Stroma Dua 's layer Descemet 's Endothelium Uvea / vascular tunic ( middle ) Choroid Capillary lamina of choroid Bruch 's membrane Sattler
's layer Ciliary body Ciliary processes Ciliary muscle Pars plicata Pars plana Iris Stroma Pupil Iris dilator muscle Iris sphincter muscle Retina ( inner )
Layers Inner limiting membrane Nerve fiber layer Ganglion cell layer Inner plexiform layer Inner nuclear layer Outer plexiform layer Outer nuclear layer
External limiting membrane Layer of rods and cones Retinal pigment epithelium Cells Photoreceptor cells ( Cone cell , Rod cell ) → ( Horizontal cell ) → Bipolar
cell → ( Amacrine cell ) → Retina ganglion cell ( Midget cell , Parasol cell , Bistratified cell , Giant retina ganglion cells , Photosensitive ganglion cell )
→ Diencephalon : P cell , M cell , K cell ,
</item 14>

<item 15>
Uvea
M cell , K cell , Muller glia Other Macula Perifoveal area Parafoveal area Fovea Foveal avascular zone Foveola Optic disc Optic cup Ora serrata Anatomical
regions of the eye Anterior segment Adnexa Fibrous tunic Anterior chamber Aqueous humour Iris Posterior chamber Ciliary body Lens Capsule of lens Zonule of Zinn
Posterior segment Vitreous chamber Vitreous body Retina Choroid Other Keratocytes Ocular immune system Optical coherence tomography Eye care professional Eye
disease Refractive error Accommodation Physiological Optics Visual perception Retrieved from `` https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Retina
In birds ( edit ) The bird retina is devoid of blood vessels , perhaps to give unobscured passage of light for forming images , thus giving better resolution .
It is , therefore , a considered view that the bird retina depends for nutrition and oxygen supply on a specialized organ , called the `` pecten '' or pecten
oculi , located on the blind spot or optic disk . This organ is extremely rich in blood vessels and is thought to supply nutrition and oxygen to the bird retina
by diffusion through the vitreous body . The pecten is highly rich in alkaline phosphatase activity and polarized cells in its bridge portion -- both befitting
its secretory role . Pecten cells are packed with dark melanin granules , which have been theorized to keep this organ warm with the absorption of stray light
falling on the pecten . This is considered to enhance metabolic rate of the pecten , thereby exporting more nutritive molecules to meet the stringent energy
requirements of the retina during long periods of exposure to light .
</item 16>

<item 17>
Retina
Function , and Evolution '' Retina -- Cell Centered Database Histology image : 07901loa -- Histology Learning System at Boston University MedlinePlus
Encyclopedia 002291 ( hide ) Anatomy of the globe of the human eye Fibrous tunic ( outer ) Sclera Episcleral layer Schlemm 's canal Trabecular meshwork Cornea
Limbus layers Epithelium Bowman 's Stroma Dua 's layer Descemet 's Endothelium Uvea / vascular tunic ( middle ) Choroid Capillary lamina of choroid Bruch 's
membrane Sattler 's layer Ciliary body Ciliary processes Ciliary muscle Pars plicata Pars plana Iris Stroma Pupil Iris dilator muscle Iris sphincter muscle
Retina ( inner ) Layers Inner limiting membrane Nerve fiber layer Ganglion cell layer Inner plexiform layer Inner nuclear layer Outer plexiform layer Outer
nuclear layer External limiting membrane Layer of rods and cones Retinal pigment epithelium Cells Photoreceptor cells ( Cone cell , Rod cell ) → ( Horizontal
cell ) → Bipolar cell → ( Amacrine cell ) → Retina ganglion cell ( Midget cell , Parasol cell ,
</item 17>

<item 18>
Uvea
( The cornea has no adjacent blood vessels and is oxygenated by direct gas exchange with the environment . ) Light absorption : the uvea improves the contrast
of the retinal image by reducing reflected light within the eye ( analogous to the black paint inside a camera ) , and also absorbs outside light transmitted
through the sclera , which is not fully opaque . In addition some uveal regions have special functions of great importance , including secretion of the aqueous
humour by the ciliary processes , control of accommodation ( focus ) by the ciliary body , and optimisation of retinal illumination by the iris 's control over
the pupil . Many of these functions are under the control of the autonomic nervous system . Pharmacology ( edit ) The pupil provides a visible example of the
neural feedback control in the body . This is subserved by a balance between the antagonistic sympathetic and parasympathetic divisions of the autonomic nervous
system . Informal pharmacological experiments have been performed on the pupil for centuries , since the pupil is readily visible , and its size can be readily
altered by applying drugs -- even crude plant extracts -- to the cornea .
</item 18>

<item 19>
Retina
Inner nuclear layer -- contains the nuclei and surrounding cell bodies ( perikarya ) of the amacrine cells , bipolar cells , and horizontal cells . Outer
plexiform layer -- projections of rods and cones ending in the rod spherule and cone pedicle , respectively . These make synapses with dendrites of bipolar
cells . In the macular region , this is known as the Fiber layer of Henle . Outer nuclear layer -- cell bodies of rods and cones . External limiting membrane --
layer that separates the inner segment portions of the photoreceptors from their cell nucleus . Layer of rods and cones -- layer of rod cells and cone cells .
Retinal pigment epithelium -- single layer of cuboidal cells ( with extrusions not shown in diagram ) . This is closest to the choroid . These layers can be
grouped into 4 main processing stages : photoreception ; transmission to bipolar cells ; transmission to ganglion cells , which also contain photoreceptors ,
the photosensitive ganglion cells ; and transmission along the optic nerve . At each synaptic stage there are also laterally connecting horizontal and amacrine
cells .
</item 19>

<item 20>
Retina
1 Common treatment modalities 3.2. 2 Uncommon treatment modalities 4 Notable researchers and discoveries 5 Additional images 6 See also 7 References 8 Further
reading 9 External links Structure ( edit ) Inverted versus non-inverted retina ( edit ) The vertebrate retina is inverted in the sense that the light sensing
cells are in back of the retina , so that light has to pass through layers of neurons and capillaries before it reaches the rods and cones . In contrast , in
the cephalopod retina the photoreceptors are in front , with processing neurons and capillaries behind them . Because of this , cephalopods do not have a blind
spot . The overlying neural fibre layer does not degrade vision in the inverted retina . The neurons are transparent and the accompanying glial cells have been
shown to act as fibre - optic channels to transport photons directly to the photoreceptors . In any case , the fovea centralis , the part of the retina with the
highest resolution , does not have a layer of blood vessels and nerve cells over it , so there is no possibility of image degradation here .
</item 20>
=== END ITEM id=04eedd5cf1672580 ===

=== ITEM id=0cbbc301b7c3b0b7 ===
Gold sentences and facts:
Sentence 0: It houses the temporal lobes of the brain and the pituitary gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of the temporal bone .
  Fact 0.0: The structure houses the temporal lobes of the brain and the pituitary gland.
  Fact 0.1: A middle fossa craniotomy is one means to surgically remove acoustic neuromas.
  Fact 0.2: Acoustic neuromas are also called vestibular schwannomas.
  Fact 0.3: Acoustic neuromas grow within the internal auditory canal of the temporal bone.

Retrieved items:
<item 1>
The passage is a collection of sources on brain evolution, including the development and structure of the mammalian and avian pallium, vertebrate forebrain and
spatial cognition, mammalian brain structure and intelligence, and the origins of the isocortex. It also cites comparative studies of cetacean and elephant
brains, alongside foundational books on vertebrate anatomy and human evolution.
</item 1>

<item 2>
Brain
The pons lies in the brainstem directly above the medulla . Among other things , it contains nuclei that control often voluntary but simple acts such as sleep ,
respiration , swallowing , bladder function , equilibrium , eye movement , facial expressions , and posture . The hypothalamus is a small region at the base of
the forebrain , whose complexity and importance belies its size . It is composed of numerous small nuclei , each with distinct connections and neurochemistry .
The hypothalamus is engaged in additional involuntary or partially voluntary acts such as sleep and wake cycles , eating and drinking , and the release of some
hormones . The thalamus is a collection of nuclei with diverse functions : some are involved in relaying information to and from the cerebral hemispheres ,
while others are involved in motivation . The subthalamic area ( zona incerta ) seems to contain action - generating systems for several types of ``
consummatory '' behaviors such as eating , drinking , defecation , and copulation . The cerebellum modulates the outputs of other brain systems , whether motor
related or thought related , to make them certain and precise .
</item 2>

<item 3>
The brain is the central organ of the nervous system in vertebrates and most invertebrates, usually located in the head near sensory organs. It is among the
body’s most complex organs. In humans, the cerebral cortex has about 15–33 billion neurons, which connect through synapses and communicate via axons carrying
action-potential signals to other brain cells and throughout the body.
</item 3>

<item 4>
Middle cranial fossa
It is traversed by the squamosal , sphenoparietal , sphenosquamosal , and sphenopetrosal sutures . It houses the temporal lobes of the brain and the pituitary
gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of
the temporal bone . Middle cranial fossa surgical anatomy as demonstrated in a right cadaver temporal bone by Dr Jack M Kartush - view from above . Contents (
hide ) 1 Middle part 2 Lateral parts 3 See also 4 References 5 Additional images 6 External links Middle part ( edit ) The middle part of the fossa presents ,
in front , the chiasmatic groove and tuberculum sellae ; the chiasmatic groove ends on either side at the optic foramen , which transmits the optic nerve and
ophthalmic artery to the orbital cavity . Behind the optic foramen the anterior clinoid process is directed backward and medialward and gives attachment to the
tentorium cerebelli .
</item 4>

<item 5>
Middle cranial fossa
p. 154 . ISBN 9781437735802 . Additional images ( edit ) Middle cranial fossa at human foetus Base of skull Middle cranial fossa Middle cranial fossa Middle
cranial fossa External links ( edit ) Wikimedia Commons has media related to Middle cranial fossa . Anatomy photo : 22 : os - 0802 at the SUNY Downstate Medical
Center Compound structures of skull Neurocranium Calvaria Diploë Asterion Pterion Stephanion Inion Bregma Lambda Fossae anterior middle posterior cranial cavity
Base of skull Fontanelle anterior posterior sphenoidal mastoid Facial skeleton Nasion Gonion Both dacryon zygomatic arch temporal fossa infratemporal fossa
pterygomaxillary fissure pterygopalatine fossa Foramina of the skull ( and canals , fissures , meatus , and hiatus ) Anterior cranial fossa to Orbit : ethmoidal
foramina anterior posterior to Nasal cavity : olfactory foramina ( CN - I ) foramen cecum Middle cranial fossa to Orbit : optic canal ( CN - II ) superior
orbital fissure ( CN - III ,
</item 5>

<item 6>
Middle cranial fossa
IV , V1 , VI ) to Pterygopalatine fossa : foramen rotundum ( CN - V2 ) pterygoid canal to Infratemporal fossa : foramen ovale ( CN - V3 ) foramen spinosum /
carotid canal other : foramen lacerum hiatus for greater petrosal nerve hiatus for lesser petrosal nerve sphenoidal emissary foramen Posterior cranial fossa
internal auditory meatus / facial canal / stylomastoid foramen ( CN - VII , VIII ) jugular foramen ( CN - IX , X ,
</item 6>

<item 7>
Mammalian brains differ from other vertebrates not only in size but also in shape. Their hindbrain and midbrain remain broadly similar, while the
forebrain—especially the cerebral cortex—becomes greatly enlarged and structurally complex. The simple, three-layered pallium of non-mammals develops into the
mammalian six-layered neocortex; the hippocampus and amygdala also expand. As cortical visual areas take over functions, the superior colliculus, a key
visual-control
</item 7>

<item 8>
The text surveys brain evolution and anatomy across invertebrates and vertebrates. Vertebrates share a neural-tube-derived brain with six major regions, but
size and structure vary; mammals chiefly expanded the forebrain and developed a layered neocortex, while primates enlarged cortical, visual, and prefrontal
areas. It covers brain–body scaling, cognition, the cerebellum, hippocampus, basal ganglia, blood–brain barrier, and invertebrate models such as *C.
</item 8>

<item 9>
Brain
Vertebrate brains are surrounded by a system of connective tissue membranes called meninges that separate the skull from the brain . Blood vessels enter the
central nervous system through holes in the meningeal layers . The cells in the blood vessel walls are joined tightly to one another , forming the blood --
brain barrier , which blocks the passage of many toxins and pathogens ( though at the same time blocking antibodies and some drugs , thereby presenting special
challenges in treatment of diseases of the brain ) . Neuroanatomists usually divide the vertebrate brain into six main regions : the telencephalon ( cerebral
hemispheres ) , diencephalon ( thalamus and hypothalamus ) , mesencephalon ( midbrain ) , cerebellum , pons , and medulla oblongata . Each of these areas has a
complex internal structure . Some parts , such as the cerebral cortex and the cerebellar cortex , consist of layers that are folded or convoluted to fit within
the available space . Other parts , such as the thalamus and hypothalamus , consist of clusters of many small nuclei .
</item 9>

<item 10>
The middle cranial fossa is the skull base’s central, deep depression, bounded by sphenoid, temporal, and parietal structures. It supports the temporal lobes
and contains the pituitary in the sella turcica; its foramina transmit major cranial nerves and vessels, including the optic, trigeminal, and middle meningeal
pathways. The optic chiasm lies below the hypothalamus, where nasal retinal fibers cross and temporal fibers remain uncrossed
</item 10>

<item 11>
Middle cranial fossa
Lateral to the foramen ovale is the foramen spinosum , for the passage of the middle meningeal vessels , and a recurrent branch from the mandibular nerve .
Medial to the foramen ovale is the foramen lacerum ; in the fresh state the lower part of this aperture is filled up by a layer of fibrocartilage , while its
upper and inner parts transmit the internal carotid artery surrounded by a plexus of sympathetic nerves . The nerve of the pterygoid canal and a meningeal
branch from the ascending pharyngeal artery pierce the layer of fibrocartilage .
</item 11>

<item 12>
Brain
The basal ganglia are a group of interconnected structures in the forebrain . The primary function of the basal ganglia appears to be action selection : they
send inhibitory signals to all parts of the brain that can generate motor behaviors , and in the right circumstances can release the inhibition , so that the
action - generating systems are able to execute their actions . Reward and punishment exert their most important neural effects by altering connections within
the basal ganglia . The olfactory bulb is a special structure that processes olfactory sensory signals and sends its output to the olfactory part of the pallium
. It is a major brain component in many vertebrates , but is greatly reduced in humans and other primates ( whose senses are dominated by information acquired
by sight rather than smell ) . Mammals The most obvious difference between the brains of mammals and other vertebrates is in terms of size . On average , a
mammal has a brain roughly twice as large as that of a bird of the same body size , and ten times as large as that of a reptile of the same body size . Size ,
however , is not the only difference : there are also substantial differences in shape .
</item 12>

<item 13>
Middle cranial fossa
Middle cranial fossa - wikipedia Middle cranial fossa Jump to : navigation , search Middle cranial fossa Base of the skull . Upper surface . ( Middle cranial
fossa is the centermost of the three indentations , in pink and yellow . ) Details Identifiers Latin fossa cranii media TA A02. 1.00. 049 FMA 54369 Anatomical
terminology ( edit on Wikidata ) The middle cranial fossa , deeper than the anterior cranial fossa , is narrow medially and widens laterally to the sides of the
skull . It is separated from the posterior fossa by the clivus and the petrous crest . It is bounded in front by the posterior margins of the lesser wings of
the sphenoid bone , the anterior clinoid processes , and the ridge forming the anterior margin of the chiasmatic groove ; behind , by the superior angles of the
petrous portions of the temporal bones and the dorsum sellæ ; laterally by the temporal squamæ , sphenoidal angles of the parietals , and greater wings of the
sphenoid .
</item 13>

<item 14>
Middle cranial fossa
Lateral parts ( edit ) The lateral parts of the middle fossa are of considerable depth , and support the temporal lobes of the brain . They are marked by
depressions for the brain convolutions and traversed by furrows for the anterior and posterior branches of the middle meningeal vessels . These furrows begin
near the foramen spinosum , and the anterior runs forward and upward to the sphenoidal angle of the parietal , where it is sometimes converted into a bony canal
; the posterior runs lateralward and backward across the temporal squama and passes on to the parietal near the middle of its lower border . The following
apertures are also to be seen . In front is the superior orbital fissure , bounded above by the small wing , below , by the great wing , and medially , by the
body of the sphenoid ; it is usually completed laterally by the orbital plate of the frontal bone .
</item 14>

<item 15>
Brain
The superior colliculus is part of the midbrain . The pallium is a layer of gray matter that lies on the surface of the forebrain and is the most complex and
most recent evolutionary development of the brain as an organ . In reptiles and mammals , it is called the cerebral cortex . Multiple functions involve the
pallium , including smell and spatial memory . In mammals , where it becomes so large as to dominate the brain , it takes over functions from many other brain
areas . In many mammals , the cerebral cortex consists of folded bulges called gyri that create deep furrows or fissures called sulci . The folds increase the
surface area of the cortex and therefore increase the amount of gray matter and the amount of information that can be stored and processed . The hippocampus ,
strictly speaking , is found only in mammals . However , the area it derives from , the medial pallium , has counterparts in all vertebrates . There is evidence
that this part of the brain is involved in complex events such as spatial memory and navigation in fishes , birds , reptiles , and mammals . The basal ganglia
are a group of interconnected structures in the forebrain .
</item 15>

<item 16>
Middle cranial fossa
On the anterior surface of the petrous portion of the temporal bone are seen the eminence caused by the projection of the superior semicircular canal ; in front
of and a little lateral to this a depression corresponding to the roof of the tympanic cavity ; the groove leading to the hiatus of the facial canal , for the
transmission of the greater superficial petrosal nerve and the petrosal branch of the middle meningeal artery ; beneath it , the smaller groove , for the
passage of the lesser superficial petrosal nerve ; and , near the apex of the bone , the depression for the semilunar ganglion and the orifice of the carotid
canal . See also ( edit ) Anterior cranial fossa Posterior cranial fossa References ( edit ) This article incorporates text in the public domain from the 20th
edition of Gray 's Anatomy ( 1918 ) Jump up ^ Mancall , Elliott L. ; Brock , David G. , eds. ( 2011 ) . `` Cranial Fossae '' . Gray 's Clinical Anatomy .
Elsevier Health Sciences . p. 154 . ISBN 9781437735802 .
</item 16>

<item 17>
The superior colliculus is in the midbrain. The pallium, an advanced forebrain layer, supports functions including smell and spatial memory; in reptiles and
mammals it forms the cerebral cortex. Mammalian cortical gyri and sulci increase processing and storage capacity. The mammalian hippocampus derives from medial
pallium, whose spatial-memory and navigation roles have counterparts across vertebrates. Basal ganglia select actions by regulating motor systems; reward and
punishment modify their connections. The olfactory bulb
</item 17>

<item 18>
Middle cranial fossa
It transmits to the orbital cavity the oculomotor , the trochlear , the ophthalmic division of the trigeminal , and the abducent nerves , some filaments from
the cavernous plexus of the sympathetic , and the orbital branch of the middle meningeal artery ; and from the orbital cavity a recurrent branch from the
lacrimal artery to the dura mater , and the ophthalmic veins . Behind the medial end of the superior orbital fissure is the foramen rotundum , for the passage
of the maxillary nerve . Behind and lateral to the foramen rotundum is the foramen ovale , which transmits the mandibular nerve , the accessory meningeal artery
, and the lesser superficial petrosal nerve . Medial to the foramen ovale is the foramen Vesalii , which varies in size in different individuals , and is often
absent ; when present , it opens below at the lateral side of the scaphoid fossa , and transmits a small vein .
</item 18>

<item 19>
Middle cranial fossa
Behind the tuberculum sellæ is a deep depression , the sella turcica , containing the fossa hypophyseos , which lodges the hypophysis , and presents on its
anterior wall the middle clinoid processes . The sella turcica is bounded posteriorly by a quadrilateral plate of bone , the dorsum sellae , the upper angles of
which are surmounted by the posterior clinoid processes : these afford attachment to the tentorium cerebelli , and below each is a notch for the abducent nerve
. On either side of the sella turcica is the carotid groove , which is broad , shallow , and curved somewhat like the italic letter f . It begins behind at the
foramen lacerum , and ends on the medial side of the anterior clinoid process , where it is sometimes converted into a foramen ( carotico - clinoid ) by the
union of the anterior with the middle clinoid process ; posteriorly , it is bounded laterally by the lingula . This groove lodges the cavernous sinus and the
internal carotid artery , the latter being surrounded by a plexus of sympathetic nerves .
</item 19>

<item 20>
Middle cranial fossa
wikipedia.org/w/index.php?title=Middle_cranial_fossa&oldid=808415657 '' Categories : Wikipedia articles incorporating text from the 20th edition of Gray 's
Anatomy ( 1918 ) Skull Hidden categories : Medicine infobox template using GraySubject or GrayPage Talk Contents About Wikipedia Deutsch فارسی Polski Edit links
This page was last edited on 2 November 2017 , at 18 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 20>
=== END ITEM id=0cbbc301b7c3b0b7 ===

=== ITEM id=eed849693a39e575 ===
Gold sentences and facts:
Sentence 0: Each state controls where it administers its bar exam . Because the MBE ( below ) is a standardized test , it must be administered on the same day across the country . That day occurs twice a year as the last Wednesday in July and the last Wednesday in February . Two states , Delaware and North Dakota , may administer their bar exams only once , in July , if they do not have enough applicants to merit a second sitting . North Dakota requires ten applicants in order to administer the February exam . Most bar exams are administered on consecutive days . Louisiana is the exception , with the Louisiana Bar Exam being a three - day examination on Monday , Wednesday and Friday . Also , Louisiana 's examination is the longest in the country in terms of examination time , with seven hours on Monday and Wednesday and seven and one half hours on Friday for a total of 21.5 hours of testing . Montana 's bar examination also occurs over a three - day period , with a total of 18 hours of testing . The bar exams in Delaware , Nevada , Ohio , South Carolina , and Texas are also three days long . The California bar exam moved to a two - day format beginning with the July , 2017 exam .
  Fact 0.0: Each state controls where it administers its bar exam.
  Fact 0.1: The MBE is a standardized test.
  Fact 0.2: The MBE must be administered on the same day across the country.
  Fact 0.3: The MBE day occurs twice a year.
  Fact 0.4: The MBE day is the last Wednesday in July and the last Wednesday in February.
  Fact 0.5: Delaware and North Dakota may administer their bar exams only once, in July.
  Fact 0.6: Delaware and North Dakota may do this if they do not have enough applicants to merit a second sitting.
  Fact 0.7: North Dakota requires ten applicants in order to administer the February exam.
  Fact 0.8: Most bar exams are administered on consecutive days.
  Fact 0.9: Louisiana is the exception to consecutive-day bar exams.
  Fact 0.10: The Louisiana Bar Exam is a three-day examination on Monday, Wednesday and Friday.
  Fact 0.11: Louisiana's examination is the longest in the country in terms of examination time.
  Fact 0.12: Louisiana's examination has seven hours on Monday and Wednesday.
  Fact 0.13: Louisiana's examination has seven and one half hours on Friday.
  Fact 0.14: Louisiana's examination totals 21.5 hours of testing.
  Fact 0.15: Montana's bar examination occurs over a three-day period.
  Fact 0.16: Montana's bar examination totals 18 hours of testing.
  Fact 0.17: The bar exams in Delaware, Nevada, Ohio, South Carolina, and Texas are three days long.
  Fact 0.18: The California bar exam moved to a two-day format beginning with the July 2017 exam.
Sentence 1: To refresh their memory on `` black - letter rules '' tested on the bar , most students engage in a regimen of study ( called `` bar review '' ) between graduating from law school and sitting for the bar . For bar review , most students in the United States attend a private bar review course which is provided by a third - party company and not their law school .
  Fact 1.0: Most students engage in a regimen of study called bar review.
  Fact 1.1: Bar review is done to refresh memory on black-letter rules tested on the bar.
  Fact 1.2: Bar review is done between graduating from law school and sitting for the bar.
  Fact 1.3: For bar review, most students in the United States attend a private bar review course.
  Fact 1.4: The private bar review course is provided by a third-party company.
  Fact 1.5: Most students in the United States do not take their bar review course from their law school.

Retrieved items:
<item 1>
Bar examination
The new law school system that began in 2009 allows only the graduates of a law school to apply for the bar exam . Malaysia ( edit ) Main article : Certificate
in Legal Practice ( Malaysia ) Philippines ( edit ) The Philippine Bar Examination is administered once every year on the four Sundays of November ( September
before 2011 ) . It covers eight areas of law : political law , labor law and social legislation , criminal law , civil law , commercial law , taxation law ,
remedial law , and legal ethics and practical exercises . Poland ( edit ) In Poland , the bar examination is taken after graduating from a law faculty at a
university . It allows a person to undertake practice , the duration of which varies depending on the specialization . After the practical period applicants
must pass the exam held by the Professional Chambers with assistance from some members of the Ministry of Justice . Singapore ( edit ) The Singapore Bar
Examination ( Part B) is administered once every year , usually over the course of four days . The exam is generally held on the last week of November , and is
administered by the Singapore Institute of Legal Education ( SILE ) .
</item 1>

<item 2>
Bar examination
Bar examination - wikipedia Bar examination Jump to : navigation , search For other non-legal uses , see Bar ( disambiguation ) . For the broader meaning of ``
bar '' in legal contexts , see Bar ( law ) . This article possibly contains original research . Please improve it by verifying the claims made and adding inline
citations . Statements consisting only of original research should be removed . ( November 2017 ) ( Learn how and when to remove this template message ) A bar
examination is a test intended to determine whether a candidate is qualified to practice law in a given jurisdiction . Contents ( hide ) 1 Brazil 2 Canada 3
People 's Republic of China 4 England and Wales 5 France 6 Germany 7 Ghana 8 Hungary 9 Ireland 10 Iran 11 Japan 12 Korea ( South ) 13 Malaysia 14 Philippines 15
Poland 16 Singapore 17 South Africa 18 Thailand 19 United States 19.1 When exams occur 19.1. 1 Preparation for the exam 19.2 Multistate standardized
examinations 19.2. 1 Uniform Bar Examination ( UBE ) 19.2.
</item 2>

<item 3>
Bar examination
Retrieved 2017 - 01 - 23 . Jump up ^ California Bar Background information , accessed April 21 , 2009 Archived May 10 , 2009 , at the Wayback Machine . Jump up
^ William Burnham , Introduction to the Law and Legal System of the United States , 4th ed . ( St. Paul : Thomson West , 2006 ) , 135 . Jump up ^ LaCrosse ,
Nikki ( 2011 - 11 - 25 ) . `` ' Guidelines on Reciprocity or ' Admission on Motion ' among the States as per American Bar Association ' '' . LawCrossing.com .
Archived from the original on 2017 - 01 - 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Mark E. Steiner , `` International Conference on Legal Education Reform :
Cram Schooled '' , 24 Wis . Int'l L.J. 377 , 392 ( 2006 ) .
</item 3>

<item 4>
Bar examination
Criminal law , employment law , constitution law , administrative law , and tax law . Civil procedure law , bankruptcy and business reorganization law , and the
system of the court of justice . And Criminal procedure law , human rights , and law on the evidence . Each part has 10 essay questions . The pass mark is 50 .
The parts 1 - 2 are usually taken in October and the rest are usually taken in March . One does not need to pass all four parts in one year . After passing all
the written exams , there is an oral exam . Around 10,000 bar students sit the exam each year . In 2013 , 1,231 students were called to the bar , 111 of whom
did it in only one year . Quite confusingly with international norms , students called to the bar are referred to as netibandit ( เนติบัณฑิต ) , which gets
translated into English as Barrister - at - Law . The Thai legal profession , however , is a fused one and those with lawyer licenses are able to practice both
as barristers and solicitors in the British / Commonwealth sense .
</item 4>

<item 5>
Bar examination
Other states split the integrated bar membership and the admissions agency into different bodies within the judiciary ; in Texas , the Board of Law Examiners is
appointed by the Texas Supreme Court and is independent from the integrated State Bar of Texas . The bar examination in most U.S. states and territories is at
least two days long ( a few states have three - day exams ) and usually consists of : Essay questions : Essentially all jurisdictions administer several such
questions that test knowledge of general legal principles , and may also test knowledge of the state 's own law ( usually subjects such as wills , trusts and
community property , which always vary from one state to another ) . Some jurisdictions choose to use the Multistate Essay Examination ( MEE ) , drafted by the
NCBE since 1988 , for this purpose . Others may draft their own questions with this goal in mind , while some states both draft their own questions and use the
MEE . Some jurisdictions administer complicated questions that specifically test knowledge of that state 's law . Multistate standardized examinations ( below )
When exams occur ( edit ) Each state controls where it administers its bar exam .
</item 5>

<item 6>
Bar examination
Part A of the Bar Examinations are administered by SILE as well . All foreign university graduates are also required to complete an additional six - month
training known as the Relevant Legal Training , to prove practical competence with a local law firm , or practice . Both the Relevant Legal Training , and the
Singapore Bar Examinations ( Part A ) must be completed by a candidate before said candidate is allowed to commence either their Practice Training Contract , or
sit for the Singapore Bar Examinations ( Part B) . South Africa ( edit ) See Legal education : South Africa . Thailand ( edit ) In Thailand , the bar
examination is different from the lawyer licence . To practice law as a lawyer , i.e. to speak in the court , one must pass a lawyer licence examination and
does not need to be called to the bar . People take the bar examination to become qualified to take a judge or public prosecutor examination . To be called to
the bar , one must pass the written exams consisting of four parts as follows . Civil and commercial law , intellectual property law , and international trade
law . Criminal law , employment law , constitution law , administrative law , and tax law .
</item 6>

<item 7>
Bar examination
After successfully completing these courses , which generally include various examinations and practical ability tests , graduates must secure either a Training
Contract ( for those who have completed the LPC ) or a Pupillage ( for those who have completed the BPTC ) . These are akin to Articling positions in other
jurisdictions and are the final Practical stage before being granted full admission to practice . The general timescale therefore to become fully qualified
after entering Law School can range between 6 -- 7 years ( assuming no repeats are required ) . However some controversy remains about the lack of Training
Contracts and Pupillages available to graduates even after having completed the LPC / BPTC . These courses can vary in cost anywhere from £ 9,000 to £ 17,000
and are generally undertaken by students on a private basis making them incur additional costs . The final debt in student fees alone after having completed the
academic and vocational training can range between £ 20,000 - £ 25,000 . This is set to increase to £ 40,000 - £ 50,000 for students entering law school in the
years 2012 due to the increased tuition fees for Law School itself .
</item 7>

<item 8>
Bar examination
Retrieved 2 May 2015 . Jump up ^ 54 JOURNAL OF LEGAL EDUCATION 442 -- 458 Jump up ^ Suzanne Darrow - Kleinhau , `` A Response to Criticism of the Bar Exam '' ,
The Bar Examiner , May 2005 `` Archived copy '' ( PDF ) . Archived from the original on December 3 , 2010 . Retrieved 2011 - 02 - 17 . CS1 maint : BOT :
original - url status unknown ( link ) External links ( edit ) National Conference of Bar Examiners : Makers of the Multistate Bar Exam The Louisiana Supreme
Court Committee on Bar Admission NDL : 00570925 Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Bar examination
The eight practice areas covered in the examination include , Civil Law Practice , Criminal Law Practice , Ethics and Professional Responsibility , Family Law
Practice , Real Estate Practice , Insolvency Practice , and two electives to be chosen from a list of elective subjects offered , such as , Mediation ,
Arbitration , and Intellectual Property . In Singapore , the legal profession is a fused profession , granting the professional qualification of an ' Advocate
and Solicitor ' to any successful candidate of the Bar Examinations and its practical requirements . To qualify as a candidate for the Bar Examinations , an
aspiring candidate must first be a graduate from a law school or university that is on the approved list of schools mandated by the Ministry of Law . The three
universities based in Singapore offering a Bachelor of Laws degree are , National University of Singapore , Singapore Management University , and Singapore
University of Social Sciences . There are presently twenty - seven ( 27 ) foreign universities offering an approved Bachelor of Laws degree on the list ,
hailing from four countries , United Kingdom , Australia , New Zealand , and the United States of America .
</item 9>

<item 10>
Bar examination
A logbook signed by the judge on the bench has to certify their weekly attendance . By the end of the eighteenth month , they are eligible to apply to take the
Final Bar Exam by submitting their case summaries , the logbook and a research work pre-approved by the Bar . It is noteworthy , however , that during these
eighteen months , Trainees are eligible to have a limited practice of law under the supervision of their supervising Attorney . This practice does not include
Supreme Court eligible cases and certain criminal and civil cases . Candidates will be tested on Civil law , Civil Procedure , Criminal law , Criminal Procedure
, Commercial Law , Notary ( including rules pertaining Official Documents , Land & Real Estate registrations and regulations etc . ) . Each exam takes two days
, a day on oral examination in front of a judge or an attorney , and a day of essay examination , in which they will be tested on hypothetical cases submitted
to them . Successful applicants will be honoured with the title of `` First Degree Attorney '' , after they take the oath and can practice in all courts of the
country including the Supreme Court . Those who fail must redo the apprenticeship program in full or in part before taking the Final Bar Exam again .
</item 10>

<item 11>
Bar examination
The common law provinces all require prospective lawyers to complete a term of articles ( usually 10 months ) after graduation from law school during which they
work under the supervision of a qualified lawyer . The bar exams may be taken after graduation from law school , but before the commencement of articling , or
may be taken during or after articling is completed . Once the barristers ' and solicitors ' exams have been passed and the term of articles is successfully
completed , students may then be called the bar and admitted to the legal profession as lawyers ( barristers and solicitors ) . People 's Republic of China (
edit ) Main article : State Judicial Exam England and Wales ( edit ) Since the UK has a separated legal profession , Law graduates in England and Wales can take
examinations to qualify as a Barrister or a Solicitor by either undertaking the BPTC or the LPC respectively . These courses are the vocational part of the
training required under the Bar Association and The Law Society rules and are either undertaken on a full - time basis for one year or on a part - time basis
over two years .
</item 11>

<item 12>
Bar examination
Because the MBE ( below ) is a standardized test , it must be administered on the same day across the country . That day occurs twice a year as the last
Wednesday in July and the last Wednesday in February . Two states , Delaware and North Dakota , may administer their bar exams only once , in July , if they do
not have enough applicants to merit a second sitting . North Dakota requires ten applicants in order to administer the February exam . Most bar exams are
administered on consecutive days . Louisiana is the exception , with the Louisiana Bar Exam being a three - day examination on Monday , Wednesday and Friday .
Also , Louisiana 's examination is the longest in the country in terms of examination time , with seven hours on Monday and Wednesday and seven and one half
hours on Friday for a total of 21.5 hours of testing . Montana 's bar examination also occurs over a three - day period , with a total of 18 hours of testing .
The bar exams in Delaware , Nevada , Ohio , South Carolina , and Texas are also three days long . The California bar exam moved to a two - day format beginning
with the July , 2017 exam .
</item 12>

<item 13>
Bar examination
Controversy ( edit ) Arguments against bar exams ( edit ) A statement by the Society of American Law Teachers ( SALT ) articulates many criticisms of the bar
exam. . The SALT statement , however , does propose some alternative methods of bar admission that are partially test - based . A response to the SALT statement
was made by Suzanne Darrow - Kleinhau in The Bar Examiner Arguments for alternatives to the bar exam ( edit ) The NCBE published an article in 2005 addressing
alternatives to the bar exam , including a discussion of the Daniel Webster Scholar Honors Program , an alternate certification program introduced at the
University of New Hampshire School of Law ( formerly Franklin Pierce Law Center ) in that year . See also ( edit ) Bar Review Bar association IRAC for essay
tips and strategies References ( edit ) Jump up ^ `` OAB registra recorde de aprovação no 5o Exame de Ordem : quase 25 % - Educação - iG '' .
Ultimosegundo.ig.com.br . Archived from the original on 2016 - 03 - 04 . Retrieved 2017 - 01 - 23 .
</item 13>

<item 14>
Bar examination
To be called to the Singaporean Bar , all law graduates must complete the following : Sit for , and pass the Singapore Bar Examinations ( Part B) . Completed a
six - month training contract known as the Practice Training Contract with a local law firm , or practice . Subject to an order from Court , legal trainees who
have completed at least three months of their Practice Training Contract , as well as sat for and passed the Singapore Bar Examinations ( Part B ) , are able to
seek partial admission to the Bar . By applying to the Court to be part - called , candidates are granted the right to appear before the Court in specific
circumstances . In addition , all law graduates of non-Singaporean university must complete the following additional requirements : Sit for , and pass the
Singapore Bar Examinations ( Part A ) . The five subjects which are offered in this exam are , Administrative and Constitutional Law , Company Law , Criminal
Law , Evidence , and Land Law . All foreign university graduates are required to pass this exam to prove competence in Singaporean law . Part A of the Bar
Examinations are administered by SILE as well .
</item 14>

<item 15>
Bar examination
Int'l L.J. 377 , 392 ( 2006 ) . This article contrasts American bar review courses against the 18 - month cram schools used in Japan , Germany , Korea , and
Taiwan , and argues that the short length of American bar review is due to the superior pedagogical methods of American law schools and the American tradition
of relatively easy access to the legal profession ( in comparison to most countries ) . Jump up ^ Wayne L. Anderson and Marilyn J. Headrick , The Legal
Profession : Is it for you ? ( Cincinnati : Thomson Executive Press , 1996 ) , 103 . Jump up ^ `` About NCBE '' . NCBE . Archived from the original on 2017 - 01
- 23 . Retrieved 2017 - 01 - 23 . Jump up ^ Bar Admissions statistics PDF ( accessed April 21 , 2009 ) Archived October 10 , 2008 , at the Wayback Machine .
Jump up ^ Cassens Weiss , Debra ( 2010 - 04 - 29 ) . `` With Missouri Move , Idea of Uniform Bar Exam Finally Gets Legs '' . ABA Journal .
</item 15>

<item 16>
Bar examination
The exam is divided in two stages -- the first consists of 80 multiple choice questions covering all disciplines ( Ethics , Human Rights , Philosophy of Law ,
Constitutional Law , Administrative Law , Civil Law , Consumer Law , Civil Procedure Law , Criminal Law , Criminal Procedure Law , Labour Law and Labour
Procedure Law ) . The candidate must score at least 40 questions correctly to proceed to the second part of the exam , four essay questions and a drafting
project ( motion , opinion or claim document ) in Civil Law ( including Consumer Law ) , Labour Law , Criminal Law , Administrative Law , Constitutional Law ,
Corporate Law or Tax Law , and their respective procedures . The Bar examination can be taken on the graduation year . Success in the examination allows one to
practice in any court or jurisdiction of the country . Canada ( edit ) In Canada , admission to the bar is a matter of provincial or territorial jurisdiction .
All provinces except for Québec follow a common law tradition . Lawyers in every common law province are qualified as both barristers and solicitors , and must
pass a Barristers ' Examination and Solicitors ' Examination administered by the Law Society that governs the legal profession in their respective province or
territory .
</item 16>

<item 17>
Bar examination
Many students called to the bar choose to become judges or public prosecutors instead of lawyers . As the Thai bar examination ( administered and awarded by the
Thai Bar Association ) is separate from the lawyers licensing scheme ( administered and awarded by the Lawyers Council of Thailand ) , this means that judges
and public prosecutors belong to a separate licensing organization from lawyers . This is unlike in the US where judges and prosecutors most often come from the
ranks of senior lawyers and belong to the same bar . \ United states ( edit ) Bar exams are administered by agencies of individual states . In 1738 , Delaware
created the first bar exam with other American colonies soon following suit . A state bar licensing agency is invariably associated with the judicial branch of
government , because American attorneys are all officers of the court of the bar ( s ) to which they belong . Sometimes the agency is an office or committee of
the state 's highest court or intermediate appellate court . In some states which have a unified or integrated bar association ( meaning that formal membership
in a public corporation controlled by the judiciary is required to practice law therein ) , the agency is either the state bar association or a subunit thereof
.
</item 17>

<item 18>
Bar examination
The MEE and MPT , as uniform though not standardized tests , also must be administered on the same day across the country -- specifically the day before the MBE
. Preparation for the exam ( edit ) Most law schools teach students common law and how to analyze hypothetical fact patterns like a lawyer , but do not
specifically prepare law students for any particular bar exam . Only a minority of law schools offer bar preparation courses . To refresh their memory on ``
black - letter rules '' tested on the bar , most students engage in a regimen of study ( called `` bar review '' ) between graduating from law school and
sitting for the bar . For bar review , most students in the United States attend a private bar review course which is provided by a third - party company and
not their law school . Multistate standardized Examinations ( edit ) The National Conference of Bar Examiners ( NCBE ) is a U.S. based non-profit organization
that develops national ( `` multistate '' ) standardized tests for admission to the bar in individual states . The organization was founded in 1931 .
</item 18>

<item 19>
Bar examination
As of January 2017 , the Uniform Bar Examination Jurisdictions are ( date of first UBE administration in parentheses ) : Alabama ( July 2011 ) Alaska ( July
2014 ) Arizona ( July 2012 ) Colorado ( February 2012 ) Connecticut ( January 2017 ) District of Columbia ( January 2016 ) Idaho ( February 2012 ) Iowa (
February 2016 ) Kansas ( February 2016 ) Maine ( July 2017 ) Massachusetts ( January 2018 ) Minnesota ( February 2014 ) Missouri ( February 2011 ) Montana (
July 2013 ) Nebraska ( February 2013 ) New Hampshire ( February 2014 ) New Jersey ( February 2016 ) New Mexico ( January 2016 ) New York ( July 2016 ) North
Dakota ( February 2011 ) Oregon ( January 2017 ) South Carolina ( January 2017 ) Utah ( February 2013 ) Vermont ( January 2016 ) Washington ( July 2013 ) West
Virginia ( January 2017 ) Wyoming ( July 2013 ) Multistate bar examination ( MBE ) ( edit ) The Multistate Bar Examination ( MBE ) is a standardized ,
</item 19>

<item 20>
Bar examination
This exam is composed of three parts : Criminal Law , Criminal Procedural Law and Law of Criminal Enforcement Civil Law , Civil Procedural Law and Business Law
Constitutional Law , Administrative Law , Labor Law , Social Security Law and Law of the European Union . After passing these exams the candidate can practice
law as an attorney - at - law / barrister or as a secretary / judge at the court or as a prosecutor at the public prosecutor 's office or in - house legal
counsel or may operate individually at any field of law . Ireland ( edit ) The bar exams in Ireland are the preserve of the Honorable Society of King 's Inns ,
which runs a series of fourteen exams over ten weeks , from March to June each year , for those enrolled as students in its one - year Barrister - at - Law
degree course . These exams cover such skills as advocacy , research and opinion writing , consulting with clients , negotiation , drafting of legal documents
and knowledge of civil and criminal procedure . For those who fail to meet the requisite 50 % pass mark , repeats are held in the following August and September
.
</item 20>
=== END ITEM id=eed849693a39e575 ===
