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

=== ITEM id=77659c2def4e6c19 ===
Gold sentences and facts:
Sentence 0: The optic chiasm or optic chiasma ( / ɒptɪk kaɪæzəm / ; Greek χίασμα , `` crossing '' , from the Greek χιάζω ' to mark with an X ' , after the Greek letter ' Χ ' , chi ) is the part of the brain where the optic nerves partially cross . The optic chiasm is located at the bottom of the brain immediately below the hypothalamus . The optic chiasm is found in all vertebrates , although in cyclostomes ( lampreys and hagfishes ) it is located within the brain .
  Fact 0.0: The optic chiasm is also called the optic chiasma.
  Fact 0.1: The name optic chiasm comes from the Greek word chiasma, meaning crossing.
  Fact 0.2: The name optic chiasm comes from the Greek word chiazo, meaning to mark with an X.
  Fact 0.3: The name optic chiasm is after the Greek letter chi.
  Fact 0.4: The optic chiasm is the part of the brain where the optic nerves partially cross.
  Fact 0.5: The optic chiasm is located at the bottom of the brain.
  Fact 0.6: The optic chiasm is located immediately below the hypothalamus.
  Fact 0.7: The optic chiasm is found in all vertebrates.
  Fact 0.8: In cyclostomes (lampreys and hagfishes), the optic chiasm is located within the brain.

Retrieved items:
<item 1>
Middle cranial fossa
It transmits to the orbital cavity the oculomotor , the trochlear , the ophthalmic division of the trigeminal , and the abducent nerves , some filaments from
the cavernous plexus of the sympathetic , and the orbital branch of the middle meningeal artery ; and from the orbital cavity a recurrent branch from the
lacrimal artery to the dura mater , and the ophthalmic veins . Behind the medial end of the superior orbital fissure is the foramen rotundum , for the passage
of the maxillary nerve . Behind and lateral to the foramen rotundum is the foramen ovale , which transmits the mandibular nerve , the accessory meningeal artery
, and the lesser superficial petrosal nerve . Medial to the foramen ovale is the foramen Vesalii , which varies in size in different individuals , and is often
absent ; when present , it opens below at the lateral side of the scaphoid fossa , and transmits a small vein .
</item 1>

<item 2>
Optic chiasm
The optic chiasm is located at the bottom of the brain immediately below the hypothalamus . The optic chiasm is found in all vertebrates , although in
cyclostomes ( lampreys and hagfishes ) it is located within the brain . Contents ( hide ) 1 Structure 2 Other animals 3 Additional images 4 History 5 See also 6
References 7 External links Structure ( edit ) The optic nerve fibres on the nasal sides of each retina cross over ( decussate ) to the opposite side of the
brain via the optic nerve at the optic chiasm ( decussation of medial fibers ) . The temporal hemiretina , on the other hand , stays on the same side . The
inferonasal retina are related to anterior portion of the optic chiasm whereas superonasal retinal fibers are related to the posterior portion of the optic
chiasm . The crossing over of optic nerve fibres at the optic chiasm allows the visual cortex to receive the same hemispheric visual field from both eyes .
Superimposing and processing these monocular visual signals allow the visual cortex to generate binocular and stereoscopic vision .
</item 2>

<item 3>
Retina
Parasol cell , Bistratified cell , Giant retina ganglion cells , Photosensitive ganglion cell ) → Diencephalon : P cell , M cell , K cell , Muller glia Other
Macula Perifoveal area Parafoveal area Fovea Foveal avascular zone Foveola Optic disc Optic cup Ora serrata Anatomical regions of the eye Anterior segment
Adnexa Fibrous tunic Anterior chamber Aqueous humour Iris Posterior chamber Ciliary body Lens Capsule of lens Zonule of Zinn Posterior segment Vitreous chamber
Vitreous body Retina Choroid Other Keratocytes Ocular immune system Optical coherence tomography Eye care professional Eye disease Refractive error
Accommodation Physiological Optics Visual perception Optical illusions List of optical illusions Afterimage Barberpole Bezold Blivet Café wall Cornsweet
Delboeuf Ebbinghaus Ehrenstein Flash lag Fraser spiral Grid Hering Jastrow Mach McCollough Müller - Lyer Necker Orbison Penrose stairs triangle Peripheral drift
Poggendorff Ponzo Rubin Sander Schroeder Ternus Vertical -- horizontal White 's Wundt Zöllner Related Auditory Tactile
</item 3>

<item 4>
Retina
The layers and anatomical correlation are as follows : OCT scan of the macular area of a retina at 800 nm , axial resolution 3 μm From innermost to outermost ,
the layers identifiable by OCT are as follows : # OCT Layer / Conventional Label Anatomical Correlate Reflectivity on OCT Specific anatomical boundaries ?
Additional references Posterior cortical vitreous Posterior cortical vitreous Hyper - reflective Yes Preretinal space In eyes where the vitreous has fully or
partially detached from the retina , this is the space created between the posterior cortical vitreous face and the internal limiting membrane of the retina .
Hypo - reflective Internal limiting membrane ( ILM ) Formed by Müller cell endfeet ( unclear if it can be observed on OCT ) Hyper - reflective No Nerve fiber
layer ( NFL ) Ganglion cell axons travelling towards the optic nerve Ganglion cell layer ( GCL ) Ganglion cell bodies ( and some displaced amacrine cells ) Hypo
- reflective 5 Inner plexiform layer ( IPL ) Synapses between bipolar , amacrine and ganglion cells Hyper - reflective 6 Inner nuclear layer ( INL ) a )
Horizontal ,
</item 4>

<item 5>
Optic chiasm
See also ( edit ) Wikimedia Commons has media related to Optic chiasm . Chiasmal syndrome References ( edit ) Jump up ^ Colman , Andrew M. ( 2006 ) . Oxford
Dictionary of Psychology ( 2nd ed . ) . Oxford University Press . p. 530 . ISBN 0 - 19 - 861035 - 1 . Jump up ^ Bainbridge , David ( 30 June 2009 ) . Beyond the
Zonules of Zinn : A Fantastic Journey Through Your Brain . Harvard University Press . p. 162 . ISBN 978 - 0 - 674 - 02042 - 9 . Retrieved 22 November 2015 .
Jump up ^ de Lussanet , Marc H.E. ; Osse , Jan W.M. ( 2012 ) . `` An ancestral axial twist explains the contralateral forebrain and the optic chiasm in
vertebrates '' . Animal Biology . 62 ( 2 ) : 193 -- 216 . arXiv : 1003.1872 .
</item 5>

<item 6>
Optic chiasm
Nucleus Branches lingual Retrieved from `` https://en.wikipedia.org/w/index.php?title=Optic_chiasm&oldid=815119276 '' Categories : Cerebrum Visual system Optic
nerve Hidden categories : Medicine infobox template using GraySubject or GrayPage Articles containing Ancient Greek - language text All articles with unsourced
statements Articles with unsourced statements from January 2016 Talk Contents About Wikipedia Čeština Deutsch Eesti Español فارسی Français Italiano עברית
Nederlands Polski Português Русский Simple English Српски / srpski Svenska தமிழ் 中文 Edit links This page was last edited on 12 December 2017 , at 21 : 54 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
Optic chiasm
arXiv : 1003.1872 . doi : 10.1163 / 157075611X617102 . ISSN 1570 - 7555 . Jump up ^ Purves , Dale ; Augustine , George ; Fitzpatrick , David ; Hall , William ;
LaMantia , Anthony - Samuel ; White , Leonard ( 2012 ) . Neuroscience . Sinauer Associates . p. 261 . ISBN 978 - 0 - 87893 - 695 - 3 . Jump up ^ `` eye , human
. '' Encyclopædia Britannica from Encyclopædia Britannica 2006 Ultimate Reference Suite DVD 2009 Jump up ^ Schmolesky MT , Wang Y , Creel DJ , Leventhal AG . ``
Abnormal retinotopic organization of the dorsal lateral geniculate nucleus of the tyrosinase - negative albino cat '' . J Comp Neurol. 427 ( 2 ) : 209 -- 19 .
</item 7>

<item 8>
Optic chiasm
PMID 4822986 . Jump up ^ Davis , Matthew C. ; Griessenauer , Christoph J. ; Bosmia , Anand N. ; Tubbs , R. Shane ; Shoja , Mohammadali M. ( 2014 - 01 - 01 ) .
`` The naming of the cranial nerves : A historical review '' . Clinical Anatomy. 27 ( 1 ) : 14 -- 19 . doi : 10.1002 / ca. 22345 . ISSN 1098 - 2353 . Jeffery G
( October 2001 ) . `` Architecture of the optic chiasm and the mechanisms that sculpt its development '' . Physiol. Rev. 81 ( 4 ) : 1393 -- 414 . PMID 11581492
. External links ( edit ) `` Anatomy diagram : 13048.000 - 1 '' . Roche Lexicon - illustrated navigator . Elsevier . Archived from the original on 2014 - 01 -
01 . ( hide ) The cranial nerves terminal Nuclei Septal nuclei Course no significant branches olfactory Nuclei
</item 8>

<item 9>
Middle cranial fossa
Lateral to the foramen ovale is the foramen spinosum , for the passage of the middle meningeal vessels , and a recurrent branch from the mandibular nerve .
Medial to the foramen ovale is the foramen lacerum ; in the fresh state the lower part of this aperture is filled up by a layer of fibrocartilage , while its
upper and inner parts transmit the internal carotid artery surrounded by a plexus of sympathetic nerves . The nerve of the pterygoid canal and a meningeal
branch from the ascending pharyngeal artery pierce the layer of fibrocartilage .
</item 9>

<item 10>
Brain
Major areas involved in controlling movement Area Location Function Ventral horn Spinal cord Contains motor neurons that directly activate muscles Oculomotor
nuclei Midbrain Contains motor neurons that directly activate the eye muscles Cerebellum Hindbrain Calibrates precision and timing of movements Basal ganglia
Forebrain Action selection on the basis of motivation Motor cortex Frontal lobe Direct cortical activation of spinal motor circuits Premotor cortex Frontal lobe
Groups elementary movements into coordinated patterns Supplementary motor area Frontal lobe Sequences movements into temporal patterns Prefrontal cortex Frontal
lobe Planning and other executive functions In addition to all of the above , the brain and spinal cord contain extensive circuitry to control the autonomic
nervous system , which works by secreting hormones and by modulating the `` smooth '' muscles of the gut . Arousal See also : Sleep Many animals alternate
between sleeping and waking in a daily cycle . Arousal and alertness are also modulated on a finer time scale by a network of brain areas . A key component of
the arousal system is the suprachiasmatic nucleus ( SCN ) , a tiny part of the hypothalamus located directly above the point at which the optic nerves from the
two eyes cross .
</item 10>

<item 11>
Optic chiasm
For example , the right visual cortex receives the temporal visual field from the left eye , and the nasal visual field from the right eye , which results in
the right visual cortex producing a binocular image of the left hemispheric visual field . The net result of optic nerve crossing over at the optic chiasm is
for the right cerebral hemisphere to sense and process left hemispheric vision , and for the left cerebral hemisphere to sense and process right hemispheric
vision . This crossing is an adaptive feature of frontally oriented eyes , found mostly in predatory animals requiring precise visual depth perception . ( Prey
animals , with laterally positioned eyes , have little binocular vision , so there is a more complete crossover of visual signals . ) Beyond the optic chiasm ,
with crossed and uncrossed fibers , the optic nerves become optic tracts . The signals are passed on to the lateral geniculate body , in turn giving them to the
occipital cortex ( the outer matter of the rear brain ) .
</item 11>

<item 12>
Evolution of the eye
In both vertebrates and octopodes , 1 represents the retina , 2 represents the nerve fibers , and 3 represents the optic nerve . Main article : Evolutionary
baggage The eyes of many animals record their evolutionary history in their contemporary anatomy . The vertebrate eye , for instance , is built `` backwards and
upside down '' , requiring `` photons of light to travel through the cornea , lens , aqueous fluid , blood vessels , ganglion cells , amacrine cells ,
horizontal cells , and bipolar cells before they reach the light - sensitive rods and cones that transduce the light signal into neural impulses , which are
then sent to the visual cortex at the back of the brain for processing into meaningful patterns . '' While such a construct has some drawbacks , it also allows
the outer retina of the vertebrates to sustain higher metabolic activities as compared to the non-inverted design . It also allowed for the evolution of the
choroid layer , including the retinal pigment epithelial ( RPE ) cells , which play an important role in protecting the photoreceptive cells from photo -
oxidative damage .
</item 12>

<item 13>
Retina
Computers operate on a single floating point number that is essentially constant from each input pixel . ( The computer pixel is basically the equivalent of a
biological photoreceptor . ) The retina performs all these calculations in parallel while the computer operates on each pixel one at a time . The retina
performs no repeated summations and shifting as would a computer . Finally , the horizontal and amacrine cells play a significant role in this process , but
that is not represented here . Here is an example of an input image and how edge detection would modify it . Once the image is spatially encoded by the centre
-- surround structures , the signal is sent out along the optic nerve ( via the axons of the ganglion cells ) through the optic chiasm to the LGN ( lateral
geniculate nucleus ) . The exact function of the LGN is unknown at this time . The output of the LGN is then sent to the back of the brain . Specifically , the
output of the LGN `` radiates '' out to the V1 primary visual cortex .
</item 13>

<item 14>
Brain
The SCN contains the body 's central biological clock . Neurons there show activity levels that rise and fall with a period of about 24 hours , circadian
rhythms : these activity fluctuations are driven by rhythmic changes in expression of a set of `` clock genes '' . The SCN continues to keep time even if it is
excised from the brain and placed in a dish of warm nutrient solution , but it ordinarily receives input from the optic nerves , through the retinohypothalamic
tract ( RHT ) , that allows daily light - dark cycles to calibrate the clock . The SCN projects to a set of areas in the hypothalamus , brainstem , and midbrain
that are involved in implementing sleep - wake cycles . An important component of the system is the reticular formation , a group of neuron - clusters scattered
diffusely through the core of the lower brain . Reticular neurons send signals to the thalamus , which in turn sends activity - level - controlling signals to
every part of the cortex . Damage to the reticular formation can produce a permanent state of coma . Sleep involves great changes in brain activity .
</item 14>

<item 15>
Retina
At each synaptic stage there are also laterally connecting horizontal and amacrine cells . The optic nerve is a central tract of many axons of ganglion cells
connecting primarily to the lateral geniculate body , a visual relay station in the diencephalon ( the rear of the forebrain ) . It also projects to the
superior colliculus , the suprachiasmatic nucleus , and the nucleus of the optic tract . It passes through the other layers , creating the optic disc in
primates . Additional structures , not directly associated with vision , are found as outgrowths of the retina in some vertebrate groups . In birds , the pecten
is a vascular structure of complex shape that projects from the retina into the vitreous humour ; it supplies oxygen and nutrients to the eye , and may also aid
in vision . Reptiles have a similar , but much simpler , structure . In adult humans , the entire retina is approximately 72 % of a sphere about 22 mm in
diameter . The entire retina contains about 7 million cones and 75 to 150 million rods .
</item 15>

<item 16>
Retina
Cells showing linear spatial summation are termed X cells ( also called parvocellular , P , or midget ganglion cells ) , and those showing non-linear summation
are Y cells ( also called magnocellular , M , or parasol retinal ganglion cells ) , although the correspondence between X and Y cells ( in the cat retina ) and
P and M cells ( in the primate retina ) is not as simple as it once seemed . In the transfer of visual signals to the brain , the visual pathway , the retina is
vertically divided in two , a temporal ( nearer to the temple ) half and a nasal ( nearer to the nose ) half . The axons from the nasal half cross the brain at
the optic chiasma to join with axons from the temporal half of the other eye before passing into the lateral geniculate body . Although there are more than 130
million retinal receptors , there are only approximately 1.2 million fibres ( axons ) in the optic nerve . So , a large amount of pre-processing is performed
within the retina . The fovea produces the most accurate information .
</item 16>

<item 17>
Optic chiasm
Optic chiasm - wikipedia Optic chiasm Jump to : navigation , search For other meanings of `` chiasm '' , see Chiasm . Optic chiasma Brain viewed from below ;
the front of the brain is above . Visual pathway with optic chiasm ( X shape ) is shown in red ( 1543 image from Andreas Vesalius ' Fabrica ) Optic nerves ,
chiasm , and optic tracts Details Part of Visual system Identifiers Latin chiasma opticum MeSH A08. 800.800. 120.680. 600 NeuroLex ID Optic chiasm TA A14. 1.08.
403 FMA 62045 Anatomical terms of neuroanatomy ( edit on Wikidata ) The optic chiasm or optic chiasma ( / ɒptɪk kaɪæzəm / ; Greek χίασμα , `` crossing '' , from
the Greek χιάζω ' to mark with an X ' , after the Greek letter ' Χ ' , chi ) is the part of the brain where the optic nerves partially cross .
</item 17>

<item 18>
Optic chiasm
Other animals ( edit ) In Siamese cats with certain genotypes of the albino gene , this wiring is disrupted , with more of the nerve - crossing than is normal ,
as a number of scholars have reported . To compensate for lack of crossing in their brains , they cross their eyes ( strabismus ) . This is also seen in albino
tigers , as Guillery & Kaas report . Additional images ( edit ) Scheme showing central connections of the optic nerves and optic tracts . Base of brain . 3D
schematic representation of optic tracts Transformations of the visual field toward the visual map on the primary visual cortex . Human brainstem anterior view
Optic chiasm Optic chiasma Cerebrum. Inferior view. Deep dissection . Cerebrum. Inferior view . Deep dissection . History ( edit ) The crossing of nerve fibres
, and the impact on vision that this had , was probably first identified by Persian physician `` Esmail Jorjani '' , who appears to be Zayn al - Din Gorgani (
1042 -- 1137 ) .
</item 18>

<item 19>
Optic chiasm
The cranial nerves terminal Nuclei Septal nuclei Course no significant branches olfactory Nuclei Anterior olfactory nucleus Course olfactory bulb olfactory
tract optic Nuclei Lateral geniculate nucleus Course optic chiasm optic tract oculomotor Nuclei Oculomotor nucleus Edinger -- Westphal nucleus Branches superior
parasympathetic root of ciliary ganglion / ciliary ganglion inferior trochlear Nucleus Branches no significant branches trigeminal Nuclei PSN Spinal trigeminal
nucleus MN TMN Course trigeminal ganglion Branches ophthalmic maxillary mandibular abducens Nucleus Branches no significant branches facial near origin
intermediate nerve geniculate inside facial canal greater petrosal pterygopalatine ganglion nerve to the stapedius chorda tympani lingual nerve submandibular
ganglion at stylomastoid foramen posterior auricular suprahyoid digastric stylohyoid parotid plexus temporal zygomatic buccal mandibular cervical Nuclei Facial
motor nucleus Solitary nucleus Superior salivary nucleus vestibulocochlear Nuclei Vestibular nuclei Cochlear
</item 19>

<item 20>
Retina
Neural signals from the rods and cones undergo processing by other neurons , whose output takes the form of action potentials in retinal ganglion cells whose
axons form the optic nerve . Several important features of visual perception can be traced to the retinal encoding and processing of light . In vertebrate
embryonic development , the retina and the optic nerve originate as outgrowths of the developing brain , specifically the embryonic diencephalon ; thus , the
retina is considered part of the central nervous system ( CNS ) and is actually brain tissue . It is the only part of the CNS that can be visualized
non-invasively . Contents ( hide ) 1 Structure 1.1 Inverted versus non-inverted retina 1.2 Retinal layers 1.2. 1 Layers imagable with Optical Coherence
Tomography ( OCT ) 1.3 Development 1.4 Blood supply 1.4. 1 Circulatory mechanisms 1.4. 1.1 In birds 1.5 Biometric identification and diagnosis of disease 2
Function 2.1 Spatial encoding 3 Clinical significance 3.1 Diagnosis 3.2 Treatment 3.2.
</item 20>
=== END ITEM id=77659c2def4e6c19 ===

=== ITEM id=bfc5f5e6d88ac940 ===
Gold sentences and facts:
Sentence 0: After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just as Meredith and Yang are approaching .
  Fact 0.0: After their plane crashes in the woods, six doctors desperately fight to stay alive.
  Fact 0.1: Dr. Meredith Grey is played by Ellen Pompeo.
  Fact 0.2: Dr. Lexie Grey is played by Chyler Leigh.
  Fact 0.3: Dr. Cristina Yang is played by Sandra Oh.
  Fact 0.4: Dr. Arizona Robbins is played by Jessica Capshaw.
  Fact 0.5: Dr. Derek Shepherd is played by Patrick Dempsey.
  Fact 0.6: Dr. Mark Sloan is played by Eric Dane.
  Fact 0.7: Meredith is relatively unscathed.
  Fact 0.8: The other doctors have serious injuries.
  Fact 0.9: The pilot, Jerry (played by James LeGros), has a major spine injury.
  Fact 0.10: Yang dislocates her arm.
  Fact 0.11: Robbins' femur is broken and sticking through the skin.
  Fact 0.12: Sloan has serious internal injuries.
  Fact 0.13: Initially, adrenaline keeps Sloan on his feet.
  Fact 0.14: Shepherd is sucked out the side of the plane and awakens alone in the woods.
  Fact 0.15: Shepherd's mangled hand was pushed through the door of the plane.
  Fact 0.16: No one is in as bad shape as Lexie.
  Fact 0.17: Lexie is crushed under a piece of the plane.
  Fact 0.18: While Meredith searches for Shepherd, Yang and Sloan try to move the debris off Lexie.
  Fact 0.19: Eventually, Yang and Sloan realize they cannot save Lexie.
  Fact 0.20: Sloan holds Lexie's hand while she dies.
  Fact 0.21: Sloan tells Lexie that he loves her.
  Fact 0.22: Sloan tells Lexie about the life the two were meant to have together.
  Fact 0.23: Lexie dies with a smile on her face.
  Fact 0.24: Meredith and Yang are approaching just as Lexie dies.
Sentence 1: `` Flight '' is the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in the United States on May 17 , 2012 . In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged .
  Fact 1.0: 'Flight' is the twenty-fourth and final episode of the eighth season of the American television medical drama Grey's Anatomy.
  Fact 1.1: 'Flight' is the show's 172nd episode overall.
  Fact 1.2: 'Flight' was written by series creator Shonda Rhimes.
  Fact 1.3: 'Flight' was directed by Rob Corn.
  Fact 1.4: 'Flight' was originally broadcast on the American Broadcasting Company (ABC) in the United States on May 17, 2012.
  Fact 1.5: In the episode, six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive.
  Fact 1.6: In the episode, Dr. Lexie Grey (played by Chyler Leigh) ultimately dies.
  Fact 1.7: Other storylines occur in Seattle.
  Fact 1.8: Dr. Richard Webber (played by James Pickens, Jr.) plans his annual dinner for the departing residents.
  Fact 1.9: Dr. Owen Hunt (played by Kevin McKidd) fires Dr. Teddy Altman (played by Kim Raver).
  Fact 1.10: Dr. Miranda Bailey (played by Chandra Wilson) gets engaged.

Retrieved items:
<item 1>
Alex Karev
com Alex Karev on IMDb ( hide ) Grey 's Anatomy Episodes Season 1 5 6 7 8 9 10 11 12 13 14 Characters ( cast members ) Meredith Grey Cristina Yang Izzie Stevens
Alex Karev George O'Malley Miranda Bailey Richard Webber Derek Shepherd Preston Burke Addison Montgomery Mark Sloan Callie Torres Lexie Grey Erica Hahn Owen
Hunt Sadie Harris Arizona Robbins Teddy Altman Jackson Avery April Kepner Amelia Shepherd Stephanie Edwards Maggie Pierce Other Awards and nominations
Soundtrack Video game Private Practice A Corazón Abierto ( Mexican telenovela ) A Corazón Abierto ( Colombian telenovela ) Portal Retrieved from ``
https://en.wikipedia.org/w/index.
</item 1>

<item 2>
Alex Karev
F.A.C.S. Family Aaron Karev ( brother ) Amber Karev ( sister ) Helen Karev ( mother ) Jimmy Evans ( father , deceased ) Nicky Evans ( half - brother ) Spouse (
s ) Izzie Stevens ( divorced ) Significant other ( s ) Olivia Harper Addison Montgomery Lexie Grey Rebecca `` Ava '' Pope Callie Torres Lucy Fields Leah Murphy
Jo Wilson Heather Brooks Relatives Naomi Evans ( stepmother ) Alexander `` Alex '' Michael Karev , M.D. is a fictional character on the ABC television series
Grey 's Anatomy , portrayed by actor Justin Chambers . Introduced as a surgical intern at the fictional Seattle Grace Hospital , Karev eventually obtained the
position of resident , later becoming a pediatric surgical fellow . His relationships with colleagues Meredith Grey ( Ellen Pompeo ) , Cristina Yang ( Sandra Oh
) , Izzie Stevens ( Katherine Heigl ) , and George O'Malley ( T.R. Knight ) formed a focal point of the series . The character is initially disliked by his
fellow interns , and is often accused of being brusque and dismissive with his patients and co-workers .
</item 2>

<item 3>
Flight (Grey's Anatomy)
Going , Gone '' `` Beautiful Doom '' `` Perfect Storm '' Season 10 `` Fear ( of the Unknown ) '' Season 11 `` I Must Have Lost it on the Wind '' `` Puzzle With
a Piece Missing '' `` Got to Be Real '' `` Only Mama Knows '' `` Bend & Break '' `` Do n't Let 's Start '' `` One Flight Down '' `` How to Save a Life '' `` She
's Leaving Home '' `` Time Stops '' `` You 're My Home '' Season 12 `` Sledgehammer '' `` Guess Who 's Coming to Dinner '' `` Something Against You '' `` Things
We Lost in the Fire '' `` The Sound of Silence '' `` Family Affair '' Season 13 `` True Colors '' Season 14 `` Danger Zone '' `` Personal Jesus '' Retrieved
from `` https://en.wikipedia.org/w/index.php?title=Flight_(Grey%27s_Anatomy)&oldid=804214813 '' Categories : Grey 's Anatomy episodes 2012 American television
episodes Hidden categories : Good articles Pages using deprecated image syntax Talk Contents About Wikipedia Português Edit links This page was last edited on 7
October 2017 , at 14 : 48 .
</item 3>

<item 4>
Flight (Grey's Anatomy)
Lexie 's death devastates Meredith , who is still desperately trying to find her husband . Eventually , she and Shepherd reunite and they fix his hand as best
as they can . Meanwhile , back at Seattle Grace Mercy West Hospital , no one is aware of what has happened to the other doctors . Dr. Richard Webber ( James
Pickens , Jr . ) prepares the annual dinner for the departing residents , which Dr. Alex Karev ( Justin Chambers ) , Dr. Jackson Avery ( Jesse Williams ) , and
Dr. April Kepner ( Sarah Drew ) are dreading . Avery makes the choice to take a job offer at Tulane Medical Center , and he and Kepner share a moment . Dr. Ben
Warren ( Jason George ) and Dr. Miranda Bailey ( Chandra Wilson ) decide to get married , even though Warren is going to start his surgical internship in Los
Angeles . After realizing Dr. Teddy Altman ( Kim Raver ) was offered a chief position at United States Army Medical Command ( MEDCOM ) and is refusing to leave
Seattle out of loyalty , Dr.
</item 4>

<item 5>
Flight (Grey's Anatomy)
`` Thursday Final Ratings : ' Big Bang Theory ' , ' Idol ' , ' Vampire Diaries ' , ' Office ' , ' Secret Circle ' , ' Grey 's ' Adjusted Up ; ' Touch ' , '
Scandal ' Adjusted Down '' . TV by the Numbers . Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Seidman , Robert ( May 20 , 2011 ) . `` Thursday Final
Ratings : ' American Idol , ' ' Big Bang , ' ' The Office , ' ' Grey 's , ' ' Mentalist ' Adjusted Up '' . TV by the Numbers . Zap2it . Retrieved May 21 , 2011
. Jump up ^ Lane , Tanya ( May 21 , 2012 ) . `` Grey 's Anatomy Season Finale Review : Tears and Gore Galore '' . Poptimal . Retrieved May 22 , 2012 . Jump up ^
Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' .
</item 5>

<item 6>
Flight (Grey's Anatomy)
Lexie 's death was also nominated under the `` Best ( Presumed ) Death '' category , while the plane crash 's aftermath was nominated as the `` Best
Non-romantic Cliffhanger '' , and the episode in entirety was nominated for the special award for `` Biggest Regret That I Did n't See It , I Just Heard or Read
About It '' . Entertainment Weekly later named the scene where Meredith is crying one of the best crying scenes of 2012 . In TVLine 's review of 2012 , Lexie 's
death was runner - up for `` Biggest Tearjerker '' . The episode is nominated at the NAACP Image Awards under the Outstanding Writing in a Dramatic Series
category for Rhimes . References ( edit ) Jump up ^ Goldberg , Lesley ( June 25 , 2012 ) . `` Emmys 2012 : ' Grey 's Anatomy 's ' Sandra Oh on Cristina 's
Emotional Season '' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 21 , 2012 . Jump up ^ Writer : Rhimes , Shonda .
</item 6>

<item 7>
Flight (Grey's Anatomy)
Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) . `` ' Grey 's Anatomy 's ' Shonda Rhimes on the Deadly Finale : ' We 're Literally Saying Goodbye to People '
'' . The Hollywood Reporter . Prometheus Global Media . Retrieved July 22 , 2012 . ^ Jump up to : Lee , Ben ( May 18 , 2012 ) . `` ' Grey 's Anatomy ' creator
Shonda Rhimes : ' Finale made me sick and sad ' '' . Digital Spy . Nat Mags . Retrieved July 22 , 2012 . ^ Jump up to : Bibel , Sara ( May 18 , 2012 ) . ``
Thursday Final Ratings : ' American Idol ' , ' Grey 's Anatomy ' , ' 30 Rock ' Adjusted Up ; ' Touch ' , ' Scandal ' Adjusted Dow '' . TV by the Numbers .
Zap2it . Retrieved July 22 , 2012 . ^ Jump up to : Kondolojy , Amanda ( May 11 , 2012 ) .
</item 7>

<item 8>
Flight (Grey's Anatomy)
I mean , how awful was it to watch one of Grey 's longest - running characters pass away so quickly -- and rather unceremoniously ? I get that Ms. Rhimes had to
do what she had to do -- and every show needs to be shaken up once in a while -- but I do n't love that Lexie was the one to die . Could it have been someone
less important somehow ? I guess it would have been too obvious to do Kepner . And you probably just do n't kill off a hottie like Mark Sloan , right ? ''
Stransky also complained about Robbins ' screams at the beginning of the episode , but enjoyed Bailey 's story . In an Entertainment Weekly poll that judged all
the television season finales of the year , Lexie 's death was voted the `` Top Tissue Moment '' , while Robbins ' injured leg and Shepherd 's mangled hand were
voted the `` Most Disturbing Image '' . The ending of the episode was also considered as the `` Best Ending to an Otherwise So - So Season '' .
</item 8>

<item 9>
Flight (Grey's Anatomy)
Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James
LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal
injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand
having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith
searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand
while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just
as Meredith and Yang are approaching . Lexie 's death devastates Meredith , who is still desperately trying to find her husband .
</item 9>

<item 10>
Flight (Grey's Anatomy)
Jump up ^ Writer : Rhimes , Shonda . Director : Corn , Rob ( May 17 , 2012 ) . `` Flight '' . Grey 's Anatomy . Season 8 . American Broadcasting Company . Jump
up ^ `` Season 8 , Episode : 24 `` Flight '' Music `` . TV Fanatic . SheKnows Entertainment . Retrieved July 22 , 2012 . Jump up ^ Dos Santos , Kristin ( May 1
, 2012 ) . `` Spoiler Chat Daily : American Horror Story Season Two Scoop ! Plus , Grey 's , True Blood and More ! '' . E ! Online . NBCUniversal . Retrieved
July 21 , 2012 . Jump up ^ Hilton , Perez ( June 24 , 2010 ) . `` Chyler Leigh Describes Filming Deets Behind Grey 's Anatomy Death ! '' . PerezHilton.com .
Retrieved July 21 , 2012 . Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) .
</item 10>

<item 11>
Flight (Grey's Anatomy)
`` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' . Digital Spy . Nat Mags . Retrieved May 22 , 2012 . Jump up ^ Stransky , Tanner ( May
18 , 2012 ) . `` ' Grey 's Anatomy ' season finale recap : A Grey Goes Down '' . Entertainment Weekly . Time Inc . Retrieved May 22 , 2012 . Jump up ^ Bierly ,
Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Chyler Leigh , ... TV Season Finale Awards : YOUR 2012 Winners ! Photo 9 of 20 '' . Entertainment Weekly . Time
Inc . Retrieved June 17 , 2012 . Jump up ^ Bierly , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo TV Season Finales TV Season Finale Awards : YOUR
2012 Winners ! Photo 12 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 .
</item 11>

<item 12>
Flight (Grey's Anatomy)
Retrieved December 16 , 2012 . External links ( edit ) `` Flight '' at ABC.com `` Flight '' on IMDb `` Flight '' at TV.com ( hide ) Grey 's Anatomy episodes
Season 1 `` A Hard Day 's Night '' `` If Tomorrow Never Comes '' Season 2 `` Into You Like a Train '' `` It 's the End of the World '' `` As We Know It '' ``
Losing My Religion '' Season 3 `` Time Has Come Today '' `` I Am a Tree '' `` Great Expectations '' `` Wishin ' and Hopin ' '' `` Did n't We Almost Have It All
? ''
</item 12>

<item 13>
Flight (Grey's Anatomy)
Flight ( Grey 's Anatomy ) - wikipedia Flight ( Grey 's Anatomy ) Jump to : navigation , search `` Flight '' Grey 's Anatomy episode Shepherd 's mangled hand ,
following an aviation accident . Episode no . Season 8 Episode 24 Directed by Rob Corn Written by Shonda Rhimes Featured music `` Featherstone '' `` Graveyard
'' Original air date May 17 , 2012 ( 2012 - 05 - 17 ) Running time 43 minutes Guest appearance ( s ) Jason George as Dr. Ben Warren James LeGros as Jerry
Episode chronology ← Previous `` Migration '' Next → `` Going , Going , Gone '' Grey 's Anatomy ( season 8 ) List of Grey 's Anatomy episodes `` Flight '' is
the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It
was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in
the United States on May 17 , 2012 .
</item 13>

<item 14>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 14>

<item 15>
Flight (Grey's Anatomy)
Mark Sloan ) 's . `` Flight '' earned Rhimes an NAACP Image Award nomination and it was also nominated under several categories of Entertainment Weekly 's
finale awards . Upon its initial airing , the episode was viewed in the United States by 11.44 million people , garnered a 4.1 / 11 Nielsen rating / share in
the 18 -- 49 demographic , ranking fourth for the night in terms of viewership , and registering as Thursday 's highest - rated drama . Contents ( hide ) 1 Plot
2 Production 3 Reception 4 References 5 External links Plot ( edit ) After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie
Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan
( Eric Dane ) desperately fight to stay alive .
</item 15>

<item 16>
Flight (Grey's Anatomy)
In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler
Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing
residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged . The episode marked
Leigh 's and Raver 's final appearance to the series . Exterior filming of the accident took place at Big Bear Lake , California . Jason George reprised his
role as a guest star , whereas James LeGros made his first appearance . The episode opened to mixed reviews from television critics , with some criticizing the
death of Lexie , but praising Leigh 's performance , in addition to Ellen Pompeo ( Dr. Meredith Grey ) 's and Eric Dane ( Dr. Mark Sloan ) 's .
</item 16>

<item 17>
Flight (Grey's Anatomy)
Owen Hunt ( Kevin McKidd ) , the chief of surgery , fires her to free her from the hospital where her husband died . As the episode ends , Hunt picks up his
messages to discover the surgical team never made it to Boise . The residents , finally excited to celebrate at Webber 's dinner , are left waiting for their
stranded friends . The remaining crash survivors are left struggling to stay awake as their last match goes out . In the closing monologue , Meredith repeats
the opening to the speech that Webber gave in the pilot episode of the series . Production ( edit ) `` It was so hard . It was physically and emotionally
challenging because you 're constantly at extremely high stakes . The physicality for Cristina , she had to do a lot of things with one arm , and I had to do a
lot of things with one shoe . You 're running around the mountain with one shoe and one arm basically and doing things that way . And it 's like we 've had this
cushy time on stages and in the hospital . But being out in the open on the side of a mountain was exhilarating ; you can not beat location work .
</item 17>

<item 18>
Flight (Grey's Anatomy)
Grey 's Anatomy has once again managed to shock with its season finale . '' While she appreciated the `` realism and authenticity that Grey 's is known for '' ,
she found the episode was `` almost too much '' as it was `` extremely gory and difficult to watch , initially because of the grisly wounds '' but later because
of the `` heavy and emotional things that transpired '' . She thought Pompeo gave one of her best performances when her character learned that her sister was
dead . Digital Spy 's Ben Lee found Leigh 's and Dane 's performances `` phenomenal '' and added that he had probably never seen a better performance from Dane
. He described the moment the two actors shared as `` truly poignant '' . To him , Lexie 's death felt like a finale , which was thus too early . As for what
was happening in Seattle Grace , he thought it was `` a bit pointless '' and `` uninteresting '' except Altman 's departure , which he deemed `` the most
significant moment at the hospital '' . Entertainment Weekly 's Tanner Stransky commented of Lexie 's death : `` It was an intense death .
</item 18>

<item 19>
Flight (Grey's Anatomy)
Everybody was very accommodating -- the crew , cast . And I opted to stay underneath ( the wreckage ) for the most part over two days rather than trying to get
in and out . '' In regard to the episode , Rhimes commented before it originally aired that it was difficult to write , largely because of the death of a main
character . She compared it to writing the season six finale , by explaining that the former was `` more painful '' to write . After the episode aired , Rhimes
repeated in a tweet that it was hard for her to write the finale , adding : `` I did not enjoy it . It made me sick and it made me sad . '' Rhimes also
explained the departure of Leigh , whose character died after the plane crash , by saying that the two came to an agreement on the decision to kill Lexie ,
after extensive discussion . Speaking of Raver 's departure whose character left Seattle Grace for MEDCOM , Rhimes elaborated that Raver was offered a contract
renewal , but declined . Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' .
</item 19>

<item 20>
Flight (Grey's Anatomy)
Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' . The episode received mixed reviews among television critics , and it outperformed
the previous episode in terms of both viewership and ratings . `` Flight '' was originally broadcast on May 17 , 2012 in the United States on the American
Broadcasting Company ( ABC ) . The episode was watched in the United States by a total of 11.44 million people , a 16.5 % ( 1.62 million ) increase from the
previous episode `` Migration '' , which garnered 9.82 million viewers . In terms of viewership , `` Flight '' ranked fourth for the night , behind the season
finales of Fox 's American Idol , and CBS 's Person of Interest and The Mentalist . In terms of Grey 's Anatomy 's other season finales , the episode was the
show 's second least - viewed finale , just behind the seventh season 's , which garnered 9.89 million viewers .
</item 20>
=== END ITEM id=bfc5f5e6d88ac940 ===

=== ITEM id=aa77c2edc278456f ===
Gold sentences and facts:
Sentence 0: The Sentencing Reform Act , part of the Comprehensive Crime Control Act of 1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission . It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law , `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who are under the U.S. Marshals Service Witness Protection Program .
  Fact 0.0: The Sentencing Reform Act was part of the Comprehensive Crime Control Act of 1984.
  Fact 0.1: The Sentencing Reform Act was a U.S. federal statute.
  Fact 0.2: The Sentencing Reform Act was intended to increase consistency in United States federal sentencing.
  Fact 0.3: The Sentencing Reform Act established the United States Sentencing Commission.
  Fact 0.4: The Sentencing Reform Act abolished federal parole.
  Fact 0.5: The abolition of federal parole did not apply to persons convicted under federal law before November 1, 1987.
  Fact 0.6: The abolition of federal parole did not apply to persons convicted under District of Columbia law.
  Fact 0.7: The abolition of federal parole did not apply to transfer treaty inmates.
  Fact 0.8: The abolition of federal parole did not apply to persons who violated military law who are in federal civilian prisons.
  Fact 0.9: The abolition of federal parole did not apply to persons who are defendants in state cases and who are under the U.S. Marshals Service Witness Protection Program.

Retrieved items:
<item 1>
Mapp v. Ohio
Place ( 1983 ) United States v. Sharpe ( 1985 ) Seizure of premises awaiting warrant Illinois v. McArthur ( 2001 ) Detention incident to search Michigan v.
Summers ( 1981 ) Muehler v. Mena ( 2005 ) Bailey v. United States ( 2013 ) Detention during vehicle stop Pennsylvania v. Mimms ( 1977 ) Maryland v. Wilson (
1997 ) Rodriguez v. United States ( 2015 ) Excessive force Tennessee v. Garner ( 1985 ) Graham v. Connor ( 1989 ) Scott v. Harris ( 2007 ) Plumhoff v. Rickard (
2014 ) Remedies Exclusionary rule Origins Adams v. New York ( 1904 ) Weeks v. United States ( 1914 ) Silverthorne Lumber Co. v. United States ( 1920 )
Impeachment exception Agnello v. United States ( 1925 ) Walder v. United States ( 1954 ) United States v. Havens ( 1980 ) James v. Illinois ( 1990 ) Good -
faith exception United States v.
</item 1>

<item 2>
California Highway Patrol
Of the incident , Ronald Reagan , who was governor of California at the time , said the following words : `` If anything worthwhile comes of this tragedy , it
should be the realization by every citizen that often the only thing that stands between them and losing everything they hold dear ... is the man wearing a
badge . '' An emotionally charged follow - up investigation followed the incident , but eventually led to a complete revision of procedures during high - risk
and felony stops . Firearms procedures have also changed fundamentally due to this incident , and physical methods of arrest have been improved . The police
baton and pepper spray have been added to the officer 's arsenal , with more in ‐ depth training in their use . The 25th anniversary of the Newhall Incident was
observed on April 6 , 1995 , at the present Newhall Area office , where a brick memorial pays tribute to Officers James Pence ( 6885 ) , Roger Gore ( 6547 ) ,
Walt Frago ( 6520 ) and George Alleyn ( 6290 ) .
</item 2>

<item 3>
California Highway Patrol
Following conviction , Gwaltney was subsequently sentenced to 90 years , being eligible for parole after serving at least 30 years . Gwaltney died in federal
custody from a heart attack . Craig Peyer ( edit ) A former officer from Poway , is serving a 25 - years - to - life prison sentence for the on - duty
strangulation and murder of 20 - year - old Cara Knott on December 27 , 1986 . After she was killed , Knott 's body was discarded over an abandoned highway
bridge . Peyer was convicted of first - degree murder in 1988 . Though he has maintained innocence ever since , Peyer has been denied parole consistently . In
2004 the parole board offered Peyer the chance to prove his alleged innocence by providing a DNA sample to compare against a drop of blood found on Cara 's shoe
, using modern DNA profiling . Peyer declined to provide a sample , nor explain why he declined to do so .
</item 3>

<item 4>
Sentencing Reform Act
This United States federal legislation article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Sentencing_Reform_Act&oldid=813388767 '' Categories : United States federal criminal legislation Penal system in the
United States United States sentencing law 1984 in law 1984 in the United States United States federal legislation stubs Hidden categories : Use dmy dates from
August 2011 All stub articles Talk About Wikipedia Add links This page was last edited on 3 December 2017 , at 12 : 21 . About Wikipedia
</item 4>

<item 5>
Sentencing Reform Act
eNotes . Retrieved 9 August 2011 . Jump up ^ `` FREQUENTLY ASKED QUESTIONS ABOUT THE LACK OF PAROLE FOR FEDERAL PRISONERS '' ( Archive ) . Families Against
Mandatory Minimums . p. 2 / 4 . Retrieved on December 13 , 2015 . Jump up ^ Stith , Kate ; Koh , Steve Y. ( 1993 ) . `` The Politics of Sentencing Reform : The
Legislative History of the Federal Sentencing Guidelines '' . Faculty Scholarship Series . Yale Law School . Retrieved 9 August 2011 . This United States
federal legislation article is a stub . You can help Wikipedia by expanding it .
</item 5>

<item 6>
Connecticut Compromise
Eighteenth Amendment Unsuccessful Equal Rights District of Columbia Voting Rights List of Amendments Bill of Rights ( Amendments 1 -- 10 ) Reconstruction
Amendments ( Amendments 13 -- 15 ) Amendment proposals in Congress Convention to propose amendments State ratifying conventions Formation History Articles of
Confederation Mount Vernon Conference Annapolis Convention Philadelphia Convention Virginia Plan New Jersey Plan Connecticut Compromise Three - Fifths
Compromise Committee of Detail Signing Independence Hall Syng inkstand The Federalist Papers Anti-Federalist Papers Massachusetts Compromise Virginia Ratifying
Convention Hillsborough Convention Rhode Island ratification Drafting and ratification timeline Clauses Appointments Appropriations Assistance of Counsel Bills
of credit Case or Controversy Citizenship Commerce Compact Compulsory Process Confrontation Congressional enforcement Contract Copyright and Patent Double
Jeopardy Due Process Equal Protection Establishment Exceptions Excessive Bail Ex post facto Extradition Free Exercise Free Speech Fugitive Slave Full Faith and
Credit General Welfare Guarantee Impeachment Import - Export Ineligibility Militia Natural - born citizen Necessary and Proper New States No Religious Test Oath
or Affirmation Origination Petition Postal Presentment Privileges and Immunities Privileges or Immunities Recess appointment Recommendation Self - Incrimination
Speech or Debate Speedy Trial State of the Union Supremacy
</item 6>

<item 7>
Sentencing Reform Act
Sentencing Reform Act - Wikipedia Sentencing Reform Act Jump to : navigation , search The Sentencing Reform Act , part of the Comprehensive Crime Control Act of
1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission
. It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law
, `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who
are under the U.S. Marshals Service Witness Protection Program . The act was passed by large majorities in both houses of Congress . References ( edit ) Jump up
^ `` An Overview of the United States Sentencing Commission '' ( PDF ) . United States Sentencing Commission . United States Sentencing Commission . Retrieved 9
August 2011 . Jump up ^ Barry L. Johnson . `` Sentencing Reform Act ( 1984 ) '' . eNotes . Retrieved 9 August 2011 .
</item 7>

<item 8>
Indian High Courts Act 1861
1994 The Prohibition of Child Marriage Act , 2006 The Scheduled Tribes and Other Traditional Forest Dwellers ( Recognition of Forest Rights ) Act , 2006 Street
Vendors Act , 2014 State Laws Anti-Superstition and Black Magic Act The Bombay Prohibition Act , 1949 Bombay Prohibition ( Gujarat Amendment ) 2009 Chhattisgarh
Food Security Act , 2012 Maharashtra Control of Organised Crime Act The Gujarat Local Authorities Laws ( Amendment ) Bill , 2009 Puducherry Prevention of
Anti-Social Activities Act State Reorganisation Andhra Pradesh Reorganisation Act , 2014 Bihar Reorganisation Act , 2000 Madhya Pradesh Reorganisation Act ,
2000 Punjab Reorganisation Act , 1966 States Reorganisation Act , 1956 Uttar Pradesh Reorganisation Act , 2000 Terrorism Unlawful Activities ( Prevention ) Act
Transport Aircraft Act Motor Vehicles Act , 1988 National Waterways Act , 2016 Inland Vessels Act Metro Railways Act , 1978 Metro Railway Act , 2002
Organisation / Body Chartered Accountants Act , 1949 Companies Act 2013 Gram Nyayalayas Act ,
</item 8>

<item 9>
Mapp v. Ohio
Dewey ( 1980 ) New York v. Burger ( 1983 ) Michigan v. Clifford ( 1984 ) City of Los Angeles v. Patel ( 2015 ) Searches in jails and prisons Bell v. Wolfish (
1979 ) Hudson v. Palmer ( 1984 ) Florence v. Board of Chosen Freeholders ( 2012 ) Searches at sea United States v. Villamonte - Marquez ( 1983 ) Warrantless
arrests Gerstein v. Pugh ( 1975 ) United States v. Watson ( 1976 ) Payton v. New York ( 1980 ) Welsh v. Wisconsin ( 1983 ) Minnesota v. Olson ( 1990 ) County of
Riverside v. McLaughlin ( 1991 ) Atwater v. City of Lago Vista ( 2001 ) Devenpeck v. Alford ( 2004 ) Virginia v. Moore ( 2008 ) Seizures Distinguishing stops
and arrests Dunaway v. New York ( 1979 ) Florida v. Royer ( 1983 ) United States v. Place ( 1983 ) United States v.
</item 9>

<item 10>
Mapp v. Ohio
employees , and patients New Jersey v. T.L.O. ( 1985 ) O'Connor v. Ortega ( 1987 ) Skinner v. Railway Labor Executives Ass'n ( 1989 ) National Treasury
Employees Union v. Von Raab ( 1989 ) Vernonia School District 47J v. Acton ( 1995 ) Chandler v. Miller ( 1997 ) Ferguson v. City of Charleston ( 2001 ) Board of
Education v. Earls ( 2002 ) Safford Unified School District v. Redding ( 2009 ) City of Ontario v. Quon ( 2010 ) `` Special needs '' searches : Property of
probationers and parolees Griffin v. Wisconsin ( 1987 ) United States v. Knights ( 2001 ) Samson v. California ( 2006 ) Administrative inspections Frank v.
Maryland ( 1959 ) Camara v. Municipal Court ( 1967 ) See v. City of Seattle ( 1967 ) Marshall v. Barlow 's , Inc. ( 1978 ) Donovan v. Dewey ( 1980 ) New York v.
Burger ( 1983 ) Michigan v.
</item 10>

<item 11>
Whistleblower Protection Act
Legislative history Introduced in the Senate as S. 20 by Carl Levin ( D -- MI ) on January 25 , 1989 Passed the Senate on March 16 , 1989 ( 97 - 0 , Roll call
vote 24 , via Senate.gov ) Passed the House on March 21 , 1989 ( Agreed voice vote ) Signed into law by President George H.W. Bush on April 10 , 1989 The
Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the
government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take )
retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file
complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority
; or a substantial and specific danger to public health or safety .
</item 11>

<item 12>
United States Bill of Rights
The most frequently litigated clause of the amendment is the last , which forbids cruel and unusual punishment . This clause was only occasionally applied by
the Supreme Court prior to the 1970s , generally in cases dealing with means of execution . In Furman v. Georgia ( 1972 ) , some members of the Court found
capital punishment itself in violation of the amendment , arguing that the clause could reflect `` evolving standards of decency '' as public opinion changed ;
others found certain practices in capital trials to be unacceptably arbitrary , resulting in a majority decision that effectively halted executions in the
United States for several years . Executions resumed following Gregg v. Georgia ( 1976 ) , which found capital punishment to be constitutional if the jury was
directed by concrete sentencing guidelines . The Court has also found that some poor prison conditions constitute cruel and unusual punishment , as in Estelle
v. Gamble ( 1976 ) and Brown v. Plata ( 2011 ) . Ninth Amendment Main article : Ninth Amendment to the United States Constitution The enumeration in the
Constitution , of certain rights , shall not be construed to deny or disparage others retained by the people .
</item 12>

<item 13>
United States Bill of Rights
194 . ^ Jump up to : Krantz , Sheldon ( 1986 ) . `` Cruel and Unusual Punishment '' . Encyclopedia of the American Constitution . -- via HighBeam Research (
subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` U * X * L Encyclopedia of U.S. History '' . UXL Encyclopedia of American History . January 1 ,
2009 . Retrieved July 15 , 2013 . ^ Jump up to : Weisberg , Robert ( 1986 ) . `` Capital Punishment '' . Encyclopedia of the American Constitution . -- via
HighBeam Research ( subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` The Constitution of the United States of America : Analysis and
Interpretation , Centennial Edition , Interim Edition : Alalysis of Cases Decided by the Supreme Court of the United States to June 26 , 2013 '' ( PDF ) .
Washington , DC : U.S. Government Printing Office . 2013 . pp. 1738 -- 39 .
</item 13>

<item 14>
Mapp v. Ohio
Sokolow ( 1989 ) Alabama v. White ( 1990 ) Minnesota v. Dickerson ( 1996 ) Illinois v. Wardlow ( 2000 ) Florida v. J.L. ( 2000 ) United States v. Arvizu ( 2002
) Hiibel v. Sixth Judicial District Court of Nevada ( 2004 ) Arizona v. Johnson ( 2009 ) Prado Navarette v. California ( 2014 ) Heien v. North Carolina ( 2014 )
Warrant Requirement Steele v. United States ( 1925 ) Johnson v. United States ( 1948 ) Franks v. Delaware ( 1978 ) Ybarra v. Illinois ( 1979 ) Maryland v.
Garrison ( 1987 ) Groh v. Ramirez ( 2004 ) United States v. Grubbs ( 2006 ) Los Angeles County v. Rettelle ( 2006 ) Mere evidence rule Boyd v. United States (
1886 ) Hale v. Henkel ( 1906 ) Gouled v. United States ( 1921 ) Marron v. United States ( 1927 ) Warden v.
</item 14>

<item 15>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 15>

<item 16>
Justice of the peace
2d 1360 ( 1979 ) . Jump up ^ The possible ambiguity of the North v. Russell holding is suggested by the West Virginia Supreme Court case State ex rel . Collins
v. Bedell , 460 S.E. 2d 636 ( W. Va . 1995 ) : `` ( I ) n North v. Russell ... the Supreme Court of the United States determined that Kentucky procedures
provided for a trial de novo , which included the right to a trial by jury , before a lawyer - judge ; therefore , the Supreme Court found it unnecessary to
decide whether the proceeding before a lay officer , which resulted in a sentence of thirty days in jail for driving under the influence , violated the
constitutional rights of the defendant . '' Bedell , 460 S.E. 2d at 643 -- 644 . ( hide ) Law Core subjects Administrative law Constitutional law Contract
Criminal law Deed Equity Evidence International law Law of obligations Procedure Civil Criminal Property law Public law Restitution Statutory law Tort Other
subjects Agricultural law Aviation law Banking law Bankruptcy Commercial law Competition law Conflict of laws Construction law Consumer protection Corporate law
Cyberlaw Election law Energy law Entertainment law Environmental law Family law Financial regulation Health law Immigration law Intellectual
</item 16>

<item 17>
Capital punishment in Australia
The last sentence of death in Western Australia ( indeed anywhere in Australia ) was passed in 1984 , but the female killer ( Brenda Hodge ) in question had her
sentence commuted to imprisonment for life , as was customary by this stage . Capital punishment was formally removed from the statutes of the state with the
passage of the Acts Amendment ( Abolition of Capital Punishment ) Act 1984 . South Australia ( edit ) The Adelaide Gaol was the site of forty - four hangings ,
from Joseph Stagg on 18 November 1840 to Glen Sabre Valance , murderer and rapist , on 24 November 1964 and three executions also occurred at Mount Gambier Gaol
. Two Ngarrindjeri men were controversially executed by hanging along the Coorong on 22 August 1840 , after a drumhead court - martial conducted by Police
Commissioner O'Halloran on the orders of Governor George Gawler . The men were found to be guilty of murdering the twenty - five survivors of the shipwreck
Maria a few months before .
</item 17>

<item 18>
Mapp v. Ohio
Ciraolo ( 1986 ) Dow Chemical Co. v. United States ( 1986 ) United States v. Dunn ( 1987 ) California v. Greenwood ( 1988 ) Florida v. Riley ( 1989 ) Skinner v.
Railway Labor Executives Ass'n ( 1989 ) United States v. Verdugo - Urquidez ( 1990 ) United States v. Bond ( 2000 ) Kyllo v. United States ( 2001 ) Illinois v.
Caballes ( 2005 ) United States v. Jones ( 2012 ) Florida v. Jardines ( 2013 ) Klayman v. Obama ( 2013 ) ACLU v. Clapper ( 2013 ) What constitutes a seizure ?
</item 18>

<item 19>
Indian High Courts Act 1861
Allied Publishers . 2002 . p. 233 . ISBN 978 - 81 - 7764 - 490 - 6 . ( hide ) Indian legislation Constitution of India ( amendments ) Indian Penal Code Code of
Criminal Procedure , 1973 Acts of the Parliament Ordinance In Force Consumer Real Estate ( Regulation and Development ) Act , 2016 Consumer Protection Act ,
1986 Essential Commodities Act Essential Services Maintenance Act Corruption Benami Transactions ( Prohibition ) Act , 1988 Black Money ( Undisclosed Foreign
Income and Assets ) and Imposition of Tax Act , 2015 Prevention of Corruption Act , 1988 The Lokpal and Lokayuktas Act , 2013 Mines and Minerals ( Development
and Regulation ) Act , 1957 Prevention of Money Laundering Act , 2002 Whistle Blowers Protection Act , 2011 Criminal Armed Forces ( Special Powers ) Act Armed
Forces Tribunal Act , 2007 Arms Act , 1959 Army Act , 1950 Criminal Law ( Amendment ) Act , 2013 Cigarettes and Other Tobacco Products Act Indian Evidence Act
Juvenile Justice ( Care and Protection of Children ) Act ,
</item 19>

<item 20>
Indian High Courts Act 1861
1987 Narcotic Drugs and Psychotropic Substances Act , 1985 Labour Bonded Labor System ( Abolition ) Act , 1976 Factories Act , 1948 , India Industrial Disputes
Act , 1947 Interstate Migrant Workmen Act 1979 Maternity Benefit ( Amendment ) Act , 2017 Minimum Wages Act 1948 National Rural Employment Guarantee Act , 2005
Sexual Harassment of Women at Workplace ( Prevention , Prohibition and Redressal ) Act , 2013 Unorganised Workers ' Social Security Act 2008 Personal Hindu
Adoptions and Maintenance Act ( 1956 ) Majority Act ( India ) Hindu Minority and Guardianship Act Hindu Succession Act , 1956 Special Marriage Act , 1954 The
Hindu Marriage Act , 1955 The Muslim Women ( Protection of Rights on Divorce ) Act 1986 Social Child Labour ( Prohibition and Regulation ) Act Indecent
Representation of Women ( Prohibition ) Act National Food Security Act , 2013 Pre-Conception and Pre-Natal Diagnostic Techniques Act , 1994 The Prohibition of
Child Marriage Act ,
</item 20>
=== END ITEM id=aa77c2edc278456f ===
