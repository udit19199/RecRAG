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

This file has 4 items.

=== ITEM id=aab3dbbbed8791b6 ===
Gold sentences and facts:
Sentence 0: The soma ( cell body ) of each pseudounipolar neuron is located within a dorsal root ganglion . The axon leaves the cell body ( and out of the dorsal root ganglion ) into the dorsal root , where it splits into two branches . The central branch goes to the posterior ( dorsal ) horn of the spinal cord , where it forms synapses with other neurons . The peripheral branch travels through the distal dorsal root into the spinal nerve all the way until skin , joint , and muscle .
  Fact 0.0: The soma (cell body) of each pseudounipolar neuron is located within a dorsal root ganglion.
  Fact 0.1: The axon leaves the cell body.
  Fact 0.2: The axon leaves the dorsal root ganglion.
  Fact 0.3: The axon goes into the dorsal root.
  Fact 0.4: In the dorsal root, the axon splits into two branches.
  Fact 0.5: The central branch of the axon goes to the posterior (dorsal) horn of the spinal cord.
  Fact 0.6: The central branch forms synapses with other neurons.
  Fact 0.7: The peripheral branch travels through the distal dorsal root.
  Fact 0.8: The peripheral branch travels into the spinal nerve.
  Fact 0.9: The peripheral branch travels all the way until skin, joint, and muscle.

Retrieved items:
<item 1>
Brain
Each sensory system begins with specialized receptor cells , such as light - receptive neurons in the retina of the eye , or vibration - sensitive neurons in
the cochlea of the ear . The axons of sensory receptor cells travel into the spinal cord or brain , where they transmit their signals to a first - order sensory
nucleus dedicated to one specific sensory modality . This primary sensory nucleus sends information to higher - order sensory areas that are dedicated to the
same modality . Eventually , via a way - station in the thalamus , the signals are sent to the cerebral cortex , where they are processed to extract the
relevant features , and integrated with signals coming from other sensory systems . Motor control Motor systems are areas of the brain that are involved in
initiating body movements , that is , in activating muscles . Except for the muscles that control the eye , which are driven by nuclei in the midbrain , all the
voluntary muscles in the body are directly innervated by motor neurons in the spinal cord and hindbrain . Spinal motor neurons are controlled both by neural
circuits intrinsic to the spinal cord , and by inputs that descend from the brain .
</item 1>

<item 2>
Motor neuron
; Mallatt , J. ( 1997 ) . Human Anatomy ( 2nd ed . ) . Menlo Park , CA : Benjamin / Cummings . ISBN 0 - 8053 - 4068 - 8 . ( hide ) Nervous tissue CNS Tissue
Types Grey matter White matter Projection fibers Association fiber Commissural fiber Lemniscus Funiculus Fasciculus Nerve tract Decussation Commissure Neuropil
Meninges Cell Types Neuronal Pyramidal Purkinje Granule Glial insulating : Myelination : Oligodendrocyte other Astrocyte Radial glial cell Ependymal cells
Tanycyte Microglia PNS General Dorsal Root Ganglion Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion ( Preganglionic nerve fibers
Postganglionic nerve fibers ) Connective tissues Epineurium Perineurium Endoneurium Nerve fascicle Neuroglia Myelination : Schwann cell Neurilemma Myelin
incisure Node of Ranvier Internodal segment Satellite glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon
</item 2>

<item 3>
Motor neuron
pp. 1090 -- 1099 . ISBN 978 - 1 - 118 - 34500 - 9 . Jump up ^ Sadler , T. ( 2010 ) . Langman 's medical embryology ( 11th ed . ) . Philadelphia : Lippincott
William & Wilkins . pp. 299 -- 301 . ISBN 978 - 0 - 7817 - 9069 - 7 . ^ Jump up to : Davis - Dusenbery , BN ; Williams , LA ; Klim , JR ; Eggan , K ( February
2014 ) . `` How to make spinal motor neurons '' . Development . 141 ( 3 ) : 491 -- 501 . doi : 10.1242 / dev. 097410 . PMID 24449832 .
</item 3>

<item 4>
Motor neuron
These columns are further explained in the table below . Motor Columns of Spinal Cord Motor Column Location in Spinal Cord Target Median Motor Column Present
entire length Axial muscles Hypaxial Motor Column Thoracic Region Body wall muscles Preganglionic Motor Column Thoracic Region Sympathetic ganglion Laterl Motor
Column Brachial and Lumbar region ( both regions are further divided into medial and lateral domains ) Muscles of the limbs Phrenic Motor Coulmn Cervical Region
Diaphragm Anatomy and Physiology ( edit ) Spinal cord tracts Location of lower motor neurons in spinal cord Upper motor neurons ( edit ) Upper motor neurons
originate in the motor cortex located in the precentral gyrus . The cells that make up the primary motor cortex are Betz cells , which are a type of pyramidal
cell . The axons of these cells descend from the cortex to form the corticospinal tract . White matter Tract ( edit ) White matter tracts are bundles of axons
and serve as means to propagate nerve impulses on a large scale . These are found in the spinal cord and appear white from the myelin surrounding axons .
</item 4>

<item 5>
Motor neuron
the command of visceral muscles is disynaptic ( involving two neurons : the general visceral motor neuron located in the CNS , which synapses onto a ganglionic
neuron , located in the PNS , which synapses onto the muscle ) . All vertebrate motor neurons are cholinergic , that is , they release the neurotransmitter
acetylcholine . Parasympathetic ganglionic neurons are also cholinergic , whereas most sympathetic ganglionic neurons are noradrenergic , that is , they release
the neurotransmitter noradrenaline . ( see Table ) Motor neurons in Regenerative medicine ( edit ) Human lower motor neurons can be generated in vitro from
embryonic stem cells and induced pluripotent stem cells . See also ( edit ) Betz cell Central chromatolysis Motor dysfunction Nerve References ( edit ) Jump up
^ Tortora , Gerard ; Derrickson , Bryan ( 2014 ) . Principles of Anatomy & Physiology ( 14th ed . ) . New Jersey : John Wiley & Sons , Inc . pp. 406 , 502 , 541
. ISBN 978 - 1 - 118 - 34500 - 9 .
</item 5>

<item 6>
Brain
Once neurons have positioned themselves , their axons sprout and navigate through the brain , branching and extending as they go , until the tips reach their
targets and form synaptic connections . In a number of parts of the nervous system , neurons and synapses are produced in excessive numbers during the early
stages , and then the unneeded ones are pruned away . For vertebrates , the early stages of neural development are similar across all species . As the embryo
transforms from a round blob of cells into a wormlike structure , a narrow strip of ectoderm running along the midline of the back is induced to become the
neural plate , the precursor of the nervous system . The neural plate folds inward to form the neural groove , and then the lips that line the groove merge to
enclose the neural tube , a hollow cord of cells with a fluid - filled ventricle at the center . At the front end , the ventricles and cord swell to form three
vesicles that are the precursors of the forebrain , midbrain , and hindbrain .
</item 6>

<item 7>
Motor neuron
These are found in the spinal cord and appear white from the myelin surrounding axons . While these tracts exist for both efferent and afferent nerves ,
efferent nerves will carry signals down the spinal cord toward their effector target . These tracts also serve as the place of origin for lower motor neurons .
There are seven major white matter motor tracts to be found in the spinal cord and are listed below : Lateral Corticospinal Tract Rubrospinal Tract Lateral
Reticulospinal Tract Vestibulospinal tract Medial Reticulospinal Tract Tectospinal Tract Anterior Corticospinal Tract Lower motor neurons ( edit ) Lower motor
neurons are those that originate in the spinal cord and directly or indirectly innervate effector targets . The target of these neurons varies , but in the
somatic nervous system the target will be some sort of muscle fiber . There are three primary categories lower motor neurons , which can be further divided in
sub-categories .
</item 7>

<item 8>
Brain
The intrinsic spinal circuits implement many reflex responses , and contain pattern generators for rhythmic movements such as walking or swimming . The
descending connections from the brain allow for more sophisticated control . The brain contains several motor areas that project directly to the spinal cord .
At the lowest level are motor areas in the medulla and pons , which control stereotyped movements such as walking , breathing , or swallowing . At a higher
level are areas in the midbrain , such as the red nucleus , which is responsible for coordinating movements of the arms and legs . At a higher level yet is the
primary motor cortex , a strip of tissue located at the posterior edge of the frontal lobe . The primary motor cortex sends projections to the subcortical motor
areas , but also sends a massive projection directly to the spinal cord , through the pyramidal tract . This direct corticospinal projection allows for precise
voluntary control of the fine details of movements . Other motor - related brain areas exert secondary effects by projecting to the primary motor areas . Among
the most important secondary areas are the premotor cortex , basal ganglia , and cerebellum .
</item 8>

<item 9>
Pseudounipolar neuron
These axonal branches should not be confused with dendrites . These sensory neurons are an exception to the typical neuron , in that they do not have separate
dendrites and an axonal process , but rather one branched process that serves both functions . The axon has a peripheral branch ( from the cell body to the
periphery : skin , joint and muscle ) and a central branch ( from the cell body to spinal cord ) . In the dorsal root ganglia ( edit ) The soma ( cell body ) of
each pseudounipolar neuron is located within a dorsal root ganglion . The axon leaves the cell body ( and out of the dorsal root ganglion ) into the dorsal root
, where it splits into two branches . The central branch goes to the posterior ( dorsal ) horn of the spinal cord , where it forms synapses with other neurons .
The peripheral branch travels through the distal dorsal root into the spinal nerve all the way until skin , joint , and muscle .
</item 9>

<item 10>
Motor neuron
segment Satellite glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon Telodendron Axon terminals Axoplasm Axolemma Neurofibril / neurofilament
Dendrite Nissl body Dendritic spine Apical dendrite / Basal dendrite Types Bipolar Unipolar Pseudounipolar Multipolar Interneuron Renshaw Afferent nerve fiber /
Sensory neuron GSA GVA SSA SVA fibers Ia or Aα Ib or Golgi or Aα II or Aβ and Aγ III or Aδ or fast pain IV or C or slow pain Efferent nerve fiber / Motor neuron
GSE GVE SVE Upper motor neuron Lower motor neuron α motorneuron β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical
synapse Synaptic vesicle Active zone Postsynaptic density Autapse Ribbon synapse Neuromuscular junction Sensory receptors Meissner 's corpuscle Merkel nerve
ending Pacinian corpuscle Ruffini ending Muscle spindle Free nerve ending Nociceptor Olfactory receptor neuron Photoreceptor cell Hair cell Taste bud Retrieved
from `` https://en.wikipedia.
</item 10>

<item 11>
Motor neuron
There are three primary categories lower motor neurons , which can be further divided in sub-categories . According to their targets , motor neurons are
classified into three broad categories : Somatic motor neurons Special visceral motor neurons General visceral motor neurons Somatic motor neurons ( edit )
Somatic motor neurons originate in the central nervous system , project their axons to skeletal muscles ( such as the muscles of the limbs , abdominal , and
intercostal muscles ) , which are involved in locomotion . The three types of these neurons are the alpha efferent neurons , beta efferent neurons , and gamma
efferent neurons . They are called efferent to indicate the flow of information from the central nervous system ( CNS ) to the periphery . Alpha motor neurons
innervate extrafusal muscle fibers , which are the main force - generating component of a muscle . Their cell bodies are in the ventral horn of the spinal cord
and they are sometimes called ventral horn cells . A single motor neuron may synapse with 150 muscle fibers on average . The motor neuron and all of the muscle
fibers to which it connects is a motor unit .
</item 11>

<item 12>
Pseudounipolar neuron
β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical synapse Synaptic vesicle Active zone Postsynaptic density Autapse
Ribbon synapse Neuromuscular junction Sensory receptors Meissner 's corpuscle Merkel nerve ending Pacinian corpuscle Ruffini ending Muscle spindle Free nerve
ending Nociceptor Olfactory receptor neuron Photoreceptor cell Hair cell Taste bud Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pseudounipolar_neuron&oldid=833952921 '' Categories : Afferent neurons Hidden categories : Pages with unresolved
properties Talk Contents About Wikipedia Čeština Deutsch Français Italiano Svenska 中文 Edit links This page was last edited on 3 April 2018 , at 05 : 01 . About
Wikipedia
</item 12>

<item 13>
Pseudounipolar neuron
Pseudounipolar neuron - wikipedia Pseudounipolar neuron Jump to : navigation , search Pseudounipolar neuron 1 : Pseudounipolar neuron , 2 : Bipolar neuron
Details System Nervous system Identifiers Latin neuron pseudounipolare TH H2. 00.06. 1.00047 Anatomical terms of neuroanatomy ( edit on Wikidata ) A
pseudounipolar neuron ( pseudo -- false , uni -- one ) is a kind of sensory neuron in the peripheral nervous system . This neuron contains an axon that has
split into two branches ; one branch runs to the periphery and the other to the spinal cord . Contents ( hide ) 1 Structure 1.1 In the dorsal root ganglia 1.2
In the sensory ganglia of cranial nerves 2 Function 2.1 Signal pathway 3 See also 4 References Structure ( edit ) By definition , a pseudounipolar neuron has
one axon with two branches : central and peripheral . These axonal branches should not be confused with dendrites .
</item 13>

<item 14>
Pseudounipolar neuron
In the sensory ganglia of cranial nerves ( edit ) Pseudounipolar neurons are also found in the sensory ganglia of cranial nerves V , VII , IX and X , all mixed
- cranial nerves . The vestibulocochlear nerve , has the bipolar neuron type in both the spiral ganglion as well as Scarpa 's ganglion . Function ( edit )
Signal pathway ( edit ) These neurons have sensory receptors on skin , joints , muscles , and other parts of the body . The area of the axon that is closest to
the receptor is the trigger zone for the neuron . The signal is conducted through the axon to the dorsal root ganglion 's cell body , then through the axon and
ending at the sensory nuclei in the posterior horn of the spinal cord . See also ( edit ) Bipolar neuron Multipolar neuron Unipolar neuron References ( edit ) ^
Jump up to : Kandel , Eric R. ; Schwartz , James H. ; Mack , Thomas M. Jessell ( 2000 ) . Principles of neural Science ( 4th ed . ) . Cambridge : McGrawHill .
p. 24 .
</item 14>

<item 15>
Motor neuron
Branch of NS Position Neurotransmitter Somatic n / a Acetylcholine Parasympathetic Preganglionic Acetylcholine Parasympathetic Ganglionic Acetylcholine
Sympathetic Preganglionic Acetylcholine Sympathetic Ganglionic Norepinephrine * * Except fibers to sweat glands and certain blood vessels Motor neuron
neurotransmitters General visceral motor neurons ( edit ) These motor neurons indirectly innervate cardiac muscle and smooth muscles of the viscera ( the
muscles of the arteries ) : they synapse onto neurons located in ganglia of the autonomic nervous system ( sympathetic and parasympathetic ) , located in the
peripheral nervous system ( PNS ) , which themselves directly innervate visceral muscles ( and also some gland cells ) . In consequence : the motor command of
skeletal and branchial muscles is monosynaptic ( involving only one motor neuron , respectively , somatic and branchial , which synapses onto the muscle ) .
</item 15>

<item 16>
Pseudounipolar neuron
. Cambridge : McGrawHill . p. 24 . ISBN 978 - 0838577011 . ^ Jump up to : MacCallum , Don . `` Peripheral Nervous System '' . Histology and Virtual Microscopy
Learning Resources . University of Michigan Medical School . Archived from the original on 7 July 2014 . Retrieved 24 June 2014 . Jump up ^ Miller 's Anatomy of
the Dog , By Howard E. Evans , Alexander de Lahunta , 4th ed , pp 565 ( hide ) Nervous tissue CNS Tissue Types Grey matter White matter Projection fibers
Association fiber Commissural fiber Lemniscus Funiculus Fasciculus Nerve tract Decussation Commissure Neuropil Meninges Cell Types Neuronal Pyramidal Purkinje
Granule Glial insulating : Myelination : Oligodendrocyte other Astrocyte Radial glial cell Ependymal cells Tanycyte Microglia PNS General Dorsal Root Ganglion
Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion (
</item 16>

<item 17>
Motor neuron
Nature Neuroscience. 15 ( 12 ) : 1636 -- 1644 . doi : 10.1038 / nn. 3242 . ISSN 1097 - 6256 . PMC 3676175 . PMID 23103965 . Jump up ^ Fitzpatrick , D. ( 2001 )
The Primary Motor Cortex : Upper Motor Neurons That Initiate Complex Voluntary Movements . In D. Purves , G.J. Augustine , D. Fitzpatrick , et al. ( Ed . ) ,
Neuroscience . Retrieved from https://www.ncbi.nlm.nih.gov/books/NBK10962/ Jump up ^ Tortora , G.J. , Derrickson , B. ( 2011 ) . The Spinal Cord and Spinal
Nerves . In B. Roesch , L. Elfers , K. Trost , et al. ( Ed . ) , Principles of Anatomy and Physiology ( pp. 443 - 468 ) . New Jersey : John Wiley & Sons , Inc .
Jump up ^ Fitzpatrick , D.
</item 17>

<item 18>
Pseudounipolar neuron
Ganglion Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion ( Preganglionic nerve fibers Postganglionic nerve fibers ) Connective tissues
Epineurium Perineurium Endoneurium Nerve fascicle Neuroglia Myelination : Schwann cell Neurilemma Myelin incisure Node of Ranvier Internodal segment Satellite
glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon Telodendron Axon terminals Axoplasm Axolemma Neurofibril / neurofilament Dendrite Nissl body
Dendritic spine Apical dendrite / Basal dendrite Types Bipolar Unipolar Pseudounipolar Multipolar Interneuron Renshaw Afferent nerve fiber / Sensory neuron GSA
GVA SSA SVA fibers Ia or Aα Ib or Golgi or Aα II or Aβ and Aγ III or Aδ or fast pain IV or C or slow pain Efferent nerve fiber / Motor neuron GSE GVE SVE Upper
motor neuron Lower motor neuron α motorneuron β motorneuron γ motorneuron Termination Synapse Electrical synapse / Gap junction Chemical
</item 18>

<item 19>
Motor neuron
A tetanic contraction is caused by constant , very high frequency stimulation - the action potentials come at such a rapid rate that individual twitches are
indistinguishable , and tension rises smoothly eventually reaching a plateau . Contents ( hide ) 1 Development 2 Anatomy and physiology 2.1 Upper motor neurons
2.2 White Matter Tract 2.3 Lower Motor Neurons 2.4 Somatic motor neurons 2.4. 1 Neuromuscular Junction 2.5 Special visceral motor neurons 2.6 General visceral
motor neurons 3 Motor neurons in regenerative medicine 4 See also 5 References 6 Sources Development ( edit ) Motor neurons begin to develop early in embryonic
development , and motor function continues to develop well into childhood . In the neural tube cells are specified to either the rostral - caudal axis or
ventral - dorsal axis . The axons of motor neurons begin to appear in the fourth week of development from the ventral region of the ventral - dorsal axis ( the
basal plate ) . This homeodomain is known as the motor neural progenitor domain ( pMN ) .
</item 19>

<item 20>
Motor neuron
Motor neuron - wikipedia Motor neuron Jump to : navigation , search Motor neuron Micrograph of the hypoglossal nucleus showing motor neurons with their
characteristic coarse Nissl substance ( `` tigroid '' cytoplasm ) . H&E - LFB stain . Details Location Ventral horn of the spinal cord , some cranial nerve
nuclei Shape Projection neuron Function Excitatory projection ( to NMJ ) Neurotransmitter UMN to LMN : glutamate ; LMN to NMJ : ACh Presynaptic connections
Primary motor cortex via the Corticospinal tract Postsynaptic connections Muscle fibers and other neurons Identifiers MeSH D009046 NeuroLex ID nifext_103 TA
A14. 2.00. 021 FMA 5867 Anatomical terms of neuroanatomy ( edit on Wikidata ) A motor neuron ( or motoneuron ) is a neuron whose cell body is located in the
motor cortex , brainstem or the spinal cord , and whose axon ( fiber ) projects to the spinal cord or outside of the spinal cord to directly or indirectly
control effector organs , mainly muscles and glands . There are two types of motor neuron -- upper motor neurons and lower motor neurons .
</item 20>
=== END ITEM id=aab3dbbbed8791b6 ===

=== ITEM id=1d8d581e5ee6acd5 ===
Gold sentences and facts:
Sentence 0:  It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
  Fact 0.0: This song is most known through the 1989 single by Kathy Mattea.
  Fact 0.1: The 1989 single by Kathy Mattea was released in conjunction with her album Willow in the Wind.
  Fact 0.2: This song was first recorded and released on the 1987 Don Williams album Traces.
  Fact 0.3: This song was also released in 1988 by Clark's husband on his album Old Friends.
Sentence 1: This is a detailed discography for American country music artist Don Williams.
  Fact 1.0: The discography is detailed.
  Fact 1.1: The discography is for American country music artist Don Williams.

Retrieved items:
<item 1>
Butterfly (Mariah Carey song)
"Butterfly" is a song by American singer and songwriter Mariah Carey from her sixth studio album of the same name.

 It was released as the second single from the album on December 1, 1997 by Columbia Records.

 The song was written, arranged and produced by Carey and Walter Afanasieff.

 "Butterfly" is a ballad combining elements of pop and gospel genres.

 Carey had originally conceived it as a house record with David Morales titled "Fly Away (Butterfly Reprise)".

 After realizing how personal the lyrics were and how they could be applied to "Butterfly", she wrote the album's title track with Afanasieff.

 On the song's lyrics, Carey sings to someone, telling them to spread their wings and release into the world on their own, like a butterfly.
</item 1>

<item 2>
Can't Help Myself
"Can't Help Myself" is the first single released by the Australian synthpop/rock band Flowers, later known as Icehouse.

 It was released in May 1980 as a 7" vinyl single on independent label, Regular Records, five months ahead of debut album "Icehouse".

 A 10" vinyl single was released in July and had a cover depicting individual images of band members diagonally across the band's name and the single's title
(see infobox at right middle).

 It peaked at #10 on the Australian Singles Charts.
</item 2>

<item 3>
Can We Talk
"Can We Talk" is a song recorded by American R&B singer Tevin Campbell and composed and produced by Babyface.

 It was the first single to be released from his double platinum second release "I'm Ready".

 The song hit top ten on the pop charts peaking at number nine on the "Billboard" Hot 100 and spent a total of three weeks at number one on the US R&B chart.

 It sold 500,000 copies and earned a gold certification from the Recording Industry Association of America.

 The song was also Nominated for a Grammy Award for Best Rhythm & Blues Vocal Performance - Male.

 It was also nominated and later won the Soul Train Music Award for Best R&B/Soul Single - Male ("Can We Talk").

 Cover versions of the hit song have been done by The Whispers, Sanchez, and Kirk Whalum (on his 2005 album "Kirk Whalum Performs the Babyface Songbook").

 The song was later covered by British boyband Code Red in 1996, for their debut album "Scarlet" and was released as the album's lead single becoming a modest
hit and reaching #1 in Asia.
</item 3>

<item 4>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 4>

<item 5>
Come On (Earl King song)
"Come On" (often called "Let the Good Times Roll") is a song written by New Orleans rhythm and blues artist Earl King.

 He first recorded the song as "Darling Honey Angel Child" in 1960 for the Ace Records subsidiary Rex.

 Later that year, he recorded it as a two-part song for Imperial Records using some new lyrics.

 Retitled "Come On", it was released in 1960 with "Come On - Part I” as the A-side backed with “Come On - Part II” (Imperial 5713).
</item 5>

<item 6>
Cedric Myton
Many years later the English group "The Beat" released "Heart Of The Congos" on their own "Go-Feat" label, as did the company "Blood And Fire", and "Heart Of
The Congos" was a big success,and rightly so, however it has to be said that had the album been released when it was first recorded it would have been a massive
success.

 Instead it was released initially in very limited numbers on Lee Perry's "Black Art" label and Perry re-mixed the album adding various external sounds, such as
"cow Horns" provided by the barritoned Burnett.

 They recorded the album "Heart of the Congos", with Lee Perry at the controls, producing what is widely considered one of the great classics of reggae.

 Later Myton pursued a solo career.

 After some time, the Congos reformed and recorded an album titled, "Back in the Black Ark".

 The group toured as well, appearing at music festivals such as the 2012 Rototom Sunsplash.
</item 6>

<item 7>
Hjärtats trakt
Hjärtats trakt was released on 20 April 1993 and is a compilation album from Swedish pop artist Per Gessle.

 The album includes songs taken from Gessle's solo albums "Per Gessle" and "Scener".

 It was also released under license by the British record company Pickwick and it is the only Gessle album released by another label than EMI.

 In 1998 the album was re-released by the Dutch record company Disky Communications B.V. which is a subsidiary of EMI.
</item 7>

<item 8>
Every Beat of My Heart (song)
"Every Beat of My Heart" is a rhythm and blues song by Johnny Otis.

 It was first recorded in 1954 by his group, The Royals (later to be known as The Midnighters).

 In 1961 Gladys Knight & the Pips recorded the song for their debut single on the Vee-Jay label.

 Credited to The Pips, it was the first of eleven releases by the group to make it to number one on the R&B/soul chart.

 It was also the group's first top ten on the "Billboard" Hot 100.

 "Every Beat of My Heart" was first recorded for the Huntom label, who later sold the master to Vee-Jay.

 At the time of the song's release, The Pips were on the Fury label where they re-recorded the song without piano.

 In an unusual occurrence, the Fury recording of the song also made the top twenty on the R&B Sides chart and also made the Hot 100.
</item 8>

<item 9>
Hate to See Your Heart Break
"Hate to See Your Heart Break" is a song by American rock band Paramore, recorded for their 2013 self-titled fourth album "Paramore".

 It was re-recorded to feature vocals by Joy Williams (formerly of The Civil Wars) for the 2014 deluxe edition of the album, the first time Paramore has
collaborated with another artist or group on a studio recording.
</item 9>

<item 10>
Luton Airport (song)
Let's put the record straight on "Luton Airport" it was born out of an advert for Campari featuring Loraine Chase and other 'Celebrity' Actors.

 It was written off the back of the advert cashing in on its success .

 It was produced by Dave Dee at WEA records.

 The lead singer was not Dina Payne but a top TV dancer named Bee Rowley who worked with many of the leading TV choreographers of the 80's including Geoff
Richer, Nigel Lithco and Arlene Phillips- Dina along with two other girls in the group supplied the backing vocals.

 Cats UK with Bee Rowley as lead singer made a follow up cover version of " Sixteen Looking for Love" which failed to reach the charts.

 The group was disbanded.

 Despite their appearances on "T.O.P and making revenue from sales none of the 'Group received a penny for their hard work and time fronting and performing the
record because as often the song writers (NOT Dave Dee - the producer) took their royalties but didn't the artists.
</item 10>

<item 11>
Night Is Fallin' in My Heart
"Night Is Fallin' in My Heart" is a song written by Dennis Linde.

 The song was first recorded by Country music artist J.P. Pennington for his 1991 album, "Whatever It Takes".

 It was later recorded and released as a single in October 1994 by American country music group Diamond Rio.

 It was the second single released from their third album, "Love a Little Stronger".

 It peaked at number 9 in the United States, and number 6 in Canada.
</item 11>

<item 12>
For You (Ricky Nelson song)
"For You" is a song written by Joe Burke and Al Dubin in 1930.

 Dubin wrote the songs for the Broadway show "42nd Street".

 The Glen Gray Orchestra recorded it with Kenny Sargent doing the vocals.

 Perry Como recorded it in November 1947, releasing the song in 1948.

 Dean Martin recorded it for an album in 1957.

 Timi Yuro also recorded the song.

 It was released on her LP "Timi Yuro" (Liberty LRP-3208 (mono) and Liberty LST-7208 (stereo)) in 1961.
</item 12>

<item 13>
Don Williams discography
This is a detailed discography for American country music artist Don Williams.
</item 13>

<item 14>
Love in Motion (song)
"Love in Motion" is the first new material released by the Australian rock synthpop band Icehouse as a 7" vinyl single-only in October 1981 on Regular Records
for the Australian market.

 The band had been known as Flowers until 27 June 1981 after which they changed their name to Icehouse, they had signed to Chrysalis Records and most of
Flowers' material was released under the new name into Europe, UK and US markets.

 "Love in Motion" peaked at #10 on the Australian singles charts.

 The B-side, "Goodnight, Mr. Matthews" was included on the 1982 album "Primitive Man" with "Love in Motion" included on the Chrysalis Records US / European
versions of the album, the UK 1983 version of the album was re-titled "Love in Motion".
</item 14>

<item 15>
Cedric Myton
Cedric Myton also sang on every track on the album "Humanity".

 This album was a big success, although Cedric Myton left The Royal Rasses shortly after the release of "Humanity", his beautiful falsetto tones on every track,
undoubtedly brought many fans to the attention of "The Royal Rasses" and the band continued without Cedric Myton, who went on to form "The Congos", alongside
Roydel Johnson, who had a rich "tenor" and Watty Burnett who provided a "Deep Barritone", which combined with Cedric Mytons rich "Falsetto" anchored The Congos,
whose music is easily distinguishable and highly regarded in not just reggae circles but worldwide.

 Unfortunately, due to both a dispute between the producer Lee"Scratch"Perry and Island Records favouritism of Bob Marley,the great first release LP from The
Congos "Heart Of The Congos" was "Shelved" because it was deemed "a strong album" and Island Records.led by Chris Blackwell felt "Heart Of The Congos" would
take away the limelight from Bob Marley.
</item 15>

<item 16>
Progressive country
Progressive country is a subgenre of country music developed in the early 1970s.

 In the late 1960s and early 1970s, mainstream country music was dominated by the slick Nashville sound and the rock-influenced Bakersfield sound of artists
like Merle Haggard.

 A new generation of country artists emerged, influenced by contemporary rock music, singer-songwriters such as Bob Dylan, and the liberal politics of the 1960s
counterculture.
</item 16>

<item 17>
Streets of Heaven (song)
"Streets of Heaven" is a song co-written and recorded by Australian country music artist Sherrié Austin.

 It was released in June 2003 as the first single and title track from her album "Streets of Heaven".

 Austin wrote the song with Paul Duncan and Al Kasha.
</item 17>

<item 18>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 18>

<item 19>
Patti Page
Clara Ann Fowler (November 8, 1927 – January 1, 2013), known by her professional name Patti Page, was an American singer of traditional pop music and country
music.

 She was the top-charting female vocalist and best-selling female artist of the 1950s, selling over 100 million records during a six-decade long career.

 She was often introduced as "the Singin' Rage, Miss Patti Page".

 New York WNEW disc-jockey William B. Williams introduced her as "A Page in my life called Patti".
</item 19>

<item 20>
Winwood (album)
Winwood is the first compilation album of music featuring Steve Winwood.

 This two-record set was issued in 1971 by United Artists Records and features music which Winwood performed with The Spencer Davis Group, Powerhouse, Traffic
and Blind Faith.

 UA Records issued this album after Winwood's band Traffic left UA when their home label Island Records set up their own American operation.

 Issued without Winwood's authorization as catalogue number UAS-9950, it was taken off the market after legal action by Winwood and Island Records.

 It was then reissued with minor changes as catalogue number UAS-9964.

 Currently out of print, it was issued on CD by Universal Music of Japan for the Japanese market.
</item 20>
=== END ITEM id=1d8d581e5ee6acd5 ===

=== ITEM id=a93021e35cf06d52 ===
Gold sentences and facts:
Sentence 0: Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.
  Fact 0.0: Wenling is a coastal county-level city.
  Fact 0.1: Wenling is in the municipal region of Taizhou.
  Fact 0.2: Taizhou is in southeastern Zhejiang province.
  Fact 0.3: Wenling is in China.
  Fact 0.4: In the Wenling dialect, Wenling is called Uen-lin Zy.
Sentence 1: Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.
  Fact 1.0: Ruili is a county-level city of Dehong Prefecture.
  Fact 1.1: Ruili is in the west of Yunnan province.
  Fact 1.2: Yunnan province is in the People's Republic of China.
  Fact 1.3: Ruili's Burmese name is ရွှေလီ.
  Fact 1.4: Ruili's Thai name is เมืองมาว.

Retrieved items:
<item 1>
Shuangta, Pulandian
Shuangta () is a town under the administration of Pulandian City in southern Liaoning province, China, located 58 km northeast of downtown Pulandian and about
120 km northeast of Dalian.

 , it has 9 villages under its administration.
</item 1>

<item 2>
Dali–Ruili Railway
The Dali–Ruili Railway or Darui Railway (), is a single-track electrified railroad under construction in Yunnan Province of Southwest China.

 The line is slated to run 336.39 km from Dali in central Yunnan to Ruili in southwestern Yunnan on the border with Myanmar.

 The line traverses rugged terrain, and bridges and tunnels will account for 75% of the total track length, including a 36-km tunnel through the Gaoligong
Mountains.

 Construction began in May 2011 and is scheduled to take six years.

 Cities and towns along route include Dali, Yangbi Yi Autonomous County, Yongping County, Baoshan, Mang City (also known as Mangshi or Dehong) and Ruili.
</item 2>

<item 3>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 3>

<item 4>
Yandang Mountains
Yandang Mountains or Yandangshan (Chinese:  雁蕩山 ,  雁荡山 ,  "Yàndàng Shān",  "Wild Goose Pond Mountain(s)") refers, in the broad sense, to a coastal mountain
range in southeastern Zhejiang province in eastern China, covering much of the prefecture-level city of Wenzhou (from Pingyang County in the south to Yueqing
County in the northeast) and extending to the county-level city of Wenling in Taizhou prefecture.

 The mountain range is divided in two by the Oujiang River, the two parts being the North Yandang and South Yandang.

 More narrowly, Yandangshan is also used more narrowly to refer to Mount Yandang , a specific part of the North Yandang around an ancient caldera near a small
town of the same name (雁荡镇 , "Yàndàng Zhèn").

 The highest peaks of North Yandang are located here, and this is also the main tourist spot.
</item 4>

<item 5>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 5>

<item 6>
Changle District
(, Foochow Romanized: Diòng-lŏ̤h) is a district located in eastern Fujian province, China.

 Administered by Fuzhou, it occupies a land area of 648 km2 and a sea area of 1327 km2 .

 Changle was established in the sixth year of Emperor Wu-De (623 AD) during the Tang Dynasty, and it became a county-level city on February 18, 1994.

 The district faces East China Sea and is connected to Mawei district by the Min River.

 Due to an increase in businesses, the province is now one of the richest province in China.

 The city was upgraded into a district on August 2017 by a government proposal.
</item 6>

<item 7>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 7>

<item 8>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 8>

<item 9>
Shanxi–Henan–Shandong Railway
The Shanxi–Henan–Shandong Railway () or the Jinyulu Railway, also known as the Shanxi South Central Railway or the Watang–Rizhao Railway, is an electrified
double-track heavy freight railway across northern China.

 The line runs 1260 km from the village of Watang in Lüliang, Shanxi Province to the port of Rizhao in Shandong Province, and is named after the three provinces
through which it passes Jin (Shanxi), Yu (Henan) and Lu (Shandong).

 The line is the world's longest heavy freight railway and is designed to facilitate the export of coal from Shanxi to overseas markets.

 The line can accommodate train speeds of up to 120 km/h .
</item 9>

<item 10>
Ruili
Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.

 It is a major border crossing between China and Myanmar, with the town of Muse located across the border.
</item 10>

<item 11>
Taiyang Subdistrict
Taiyang Subdistrict () is a subdistrict of Wafangdian, Dalian District, Liaoning, China.

 It is based around the small town of Taiyang, Taiyangsheng or Taiyangshengxiang, which lies 19 kilometres east by road of Fuzhou, 64 kilometres north by road
from Pulandian.

 To the east is the DFM reservoir.
</item 11>

<item 12>
Dongbei Special Steel
Dongbei Special Steel Group Co., Ltd. is a state-owned enterprise based in Dalian, Liaoning Province (the south most city of Northeastern China or "Dongbei").

 It was owned by State-owned Assets Supervision and Administration Commission (SASAC) of the Provincial Government of Liaoning (46.1230%) and Heilongjiang
(14.5191%), as well as a subsidiary of Liaoning SASAC (22.6839%) and China Orient Asset Management (16.6740%).
</item 12>

<item 13>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 13>

<item 14>
Wanding Border Economic Cooperation Zone
Wanding Border Economic Cooperation Zone (WTBECZ) is a Chinese State Council-approved Industrial Park based in Wanding Town, Ruili City, Dehong Prefecture,
Yunnan, China, founded in 1992 and was established to promote trade between China and Myanmar.

 The zone spans 6 km sq. and is focuses on developing trading, processing, agriculture resources and tourism.
</item 14>

<item 15>
G56 Hangzhou–Ruili Expressway
The Hangzhou–Ruili Expressway (), commonly referred to as the "Hangrui Expressway" () is an expressway in China that connects the cities of Hangzhou, Zhejiang,
and Ruili, Yunnan, a city on the border with Burma.

 When complete, it will be 2935 km in length.
</item 15>

<item 16>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 16>

<item 17>
Kaiyuan, Liaoning
Kaiyuan () is a county-level city in the northeast of Liaoning, People's Republic of China, bordering Jilin for a small section to the north.

 It is under the administration of Tieling City, the centre of which lies 33 km to the southwest.
</item 17>

<item 18>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 18>

<item 19>
Ruili Border Economic Cooperation Zone
Ruili Border Economic Cooperation Zone (RLBECZ) is a Chinese State Council-approved Industrial Park based in Ruili City, Dehong Prefecture, Yunnan, China,
founded in 1992 and was established to promote trade between China and Myanmar.

 The zone connects Ruili with Man-wing City.
</item 19>

<item 20>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 20>
=== END ITEM id=a93021e35cf06d52 ===

=== ITEM id=6cd0d07e33db482e ===
Gold sentences and facts:
Sentence 0: Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
  Fact 0.0: Uncle Tom's Cabin was serialized in The National Era for ten months.
  Fact 0.1: The serialization of Uncle Tom's Cabin in The National Era began with the June 5, 1851 issue.
  Fact 0.2: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852.
  Fact 0.3: The book edition of Uncle Tom's Cabin was published by John P. Jewett and Company.
Sentence 1: Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical , starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story 's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's Cabin in book form , she eventually consented to the request .
  Fact 1.0: Uncle Tom's Cabin first appeared as a 40-week serial in The National Era.
  Fact 1.1: The National Era was an abolitionist periodical.
  Fact 1.2: The serial started with the June 5, 1851 issue.
  Fact 1.3: Uncle Tom's Cabin was originally intended as a shorter narrative that would run for only a few weeks.
  Fact 1.4: Harriet Beecher Stowe expanded the story significantly.
  Fact 1.5: The expanded story was instantly popular.
  Fact 1.6: Several protests were sent to the National Era office when Stowe missed an issue.
  Fact 1.7: The publisher John P. Jewett contacted Stowe about turning the serial into a book because of the story's popularity.
  Fact 1.8: Stowe questioned whether anyone would read Uncle Tom's Cabin in book form.
  Fact 1.9: Stowe eventually consented to the request to publish the story as a book.
Sentence 2: Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or , Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company . Followed by A Key to Uncle Tom 's Cabin ( 1853 )
  Fact 2.0: The infobox author of Uncle Tom's Cabin is Harriet Beecher Stowe.
  Fact 2.1: The original title of Uncle Tom's Cabin is Uncle Tom's Cabin; or, Life Among the Lowly.
  Fact 2.2: The illustrator of the 1st edition of Uncle Tom's Cabin is Hammatt Billings.
  Fact 2.3: Uncle Tom's Cabin is from the United States.
  Fact 2.4: Uncle Tom's Cabin is written in English.
  Fact 2.5: Uncle Tom's Cabin is a novel.
  Fact 2.6: Uncle Tom's Cabin was serialized in The National Era for ten months, beginning with the June 5, 1851 issue.
  Fact 2.7: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852, by John P. Jewett and Company.
  Fact 2.8: Uncle Tom's Cabin is followed by A Key to Uncle Tom's Cabin (1853).
  Fact 2.9: The infobox includes an image of the Boston edition of Uncle Tom's Cabin.

Retrieved items:
<item 1>
Uncle Tom's Cabin
See also Twelve Years a Slave ( 1853 ) , bestselling narrative of free negro Solomon Northup published soon after Uncle Tom 's Cabin ( 1852 ) , which documents
facts supporting Stowe 's fictional narrative in detail , as the area where Northup was enslaved was close to the fictional setting of the plantation where much
of Stowe 's narrative takes place . History of slavery in the United States Origins of the American Civil War Ramona , an 1884 novel that attempted to do for
Native Americans in California what Uncle Tom 's Cabin had done for African Americans Riley - Bolten House , North Bethesda , Montgomery County , Maryland ,
plantation house of Isaac Riley listed on the National Register of Historic Places Timeline of the American Civil Rights Movement Collections Major collections
of Uncle Tom 's Cabin books , ephemera , and artifacts reside at the Albert and Shirley Small Special Collections Library at the University of Virginia and the
Harry Ransom Center at the University of Texas at Austin . Notes Jump up ^ Beecher Stowe , Harriet ( 1852 ) . Uncle Tom 's Cabin ; or , Life Among the Lowly .
I. Boston : John P. Jewitt .
</item 1>

<item 2>
Uncle Tom's Cabin
Uncle Tom 's Cabin - wikipedia Uncle Tom 's Cabin Jump to : navigation , search This article is about the mid-19th century novel . For other uses , see Uncle
Tom 's Cabin ( disambiguation ) . Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or ,
Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era
for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
</item 2>

<item 3>
Uncle Tom's Cabin
An engraving of Harriet Beecher Stowe from 1872 , based on an oil painting by Alonzo Chappel Stowe was partly inspired to create Uncle Tom 's Cabin by the slave
narrative The Life of Josiah Henson , Formerly a Slave , Now an Inhabitant of Canada , as Narrated by Himself ( 1849 ) . Henson , a formerly enslaved black man
, had lived and worked on a 3,700 acres ( 15 km ) tobacco plantation in North Bethesda , Maryland , owned by Isaac Riley . Henson escaped slavery in 1830 by
fleeing to the Province of Upper Canada ( now Ontario ) , where he helped other fugitive slaves settle and become self - sufficient , and where he wrote his
memoirs . Stowe acknowledged in 1853 that Henson 's writings inspired Uncle Tom 's Cabin . When Stowe 's work became a best - seller , Henson republished his
memoirs as The Memoirs of Uncle Tom and traveled on lecture tours extensively in the United States and Europe .
</item 3>

<item 4>
Uncle Tom's Cabin
Uncle Tom 's Cabin : or Life among the lowly ; frontispiece by John Gilbert ; ornamental title - page by Phiz ; and 130 engravings on wood by Matthew Urlwin
Sears , 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Pictures and stories from Uncle Tom 's Cabin ; `` The
purpose of the editor of this little work , has been to adapt it for the juvenile family circle . The verses have accordingly been written by the authoress for
the capacity of the youngest readers ... '' 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Uncle Tom 's
Cabin at Project Gutenberg Uncle Tom 's Cabin , available at Internet Archive . Scanned , illustrated original editions .
</item 4>

<item 5>
Uncle Tom's Cabin
Stowe mentioned a number of the inspirations and sources for her novel in A Key to Uncle Tom 's Cabin ( 1853 ) . This non-fiction book was intended to verify
Stowe 's claims about slavery . However , later research indicated that Stowe did not read many of the book 's cited works until after she had published her
novel . Publication The National Era , June 5 , 1851 Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical ,
starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story
significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story
's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's
Cabin in book form , she eventually consented to the request .
</item 5>

<item 6>
Uncle Tom's Cabin
Stowe , a Connecticut - born teacher at the Hartford Female Seminary and an active abolitionist , featured the character of Uncle Tom , a long - suffering black
slave around whom the stories of other characters revolve . The sentimental novel depicts the reality of slavery while also asserting that Christian love can
overcome something as destructive as enslavement of fellow human beings . Uncle Tom 's Cabin was the best - selling novel of the 19th century and the second
best - selling book of that century , following the Bible . It is credited with helping fuel the abolitionist cause in the 1850s . In the first year after it
was published , 300,000 copies of the book were sold in the United States ; one million copies in Great Britain . In 1855 , three years after it was published ,
it was called `` the most popular novel of our day . '' The impact attributed to the book is great , reinforced by a story that when Abraham Lincoln met Stowe
at the start of the Civil War , Lincoln declared , `` So this is the little lady who started this great war . ''
</item 6>

<item 7>
Uncle Tom's Cabin
4 ( January 1960 ) , pp. 421 -- 433 . Jump up ^ The Classic Text : Harriett Beecher Stowe . University of Wisconsin - Milwaukee Library . Special collection
page on traditions and interpretations of Uncle Tom 's Cabin . Retrieved May 15 , 2007 . Archived May 16 , 2008 , at the Wayback Machine . ^ Jump up to : Uncle
Tom 's Cabin , introduction by Amanda Claybaugh , Barnes and Noble Classics , New York , 2003 , p. xvii . Jump up ^ A.M. Arnett , `` Review of James Baird
Weaver by Fred Emory Haynes '' , Political Science Quarterly , Vol. 35 , No. 1 ( March 1920 ) , pp. 154 -- 157 ; and profile of James Baird Weaver Archived
January 2 , 2007 , at the Wayback Machine. , accessed February 17 , 2007 . Jump up ^ Nassau Senior , quoted in Ephraim Douglass Adams , Great Britain and the
American Civil War ( 1958 ) , p. 33 .
</item 7>

<item 8>
Uncle Tom's Cabin
The book was translated into all major languages , and in the United States it became the second best - selling book after the Bible . A number of the early
editions carried an introduction by Rev James Sherman , a Congregational minister in London noted for his abolitionist views . Uncle Tom 's Cabin sold equally
well in Britain , with the first London edition appearing in May 1852 and selling 200,000 copies . In a few years over 1.5 million copies of the book were in
circulation in Britain , although most of these were infringing copies ( a similar situation occurred in the United States ) . Plot Eliza escapes with her son ,
Tom sold `` down the River '' Full - page illustration by Hammatt Billings for Uncle Tom 's Cabin depicts Eliza telling Uncle Tom that he has been sold and she
is running away to save her child ( first edition : Boston : John P. Jewett and Company , 1852 ) . The book opens with a Kentucky farmer named Arthur Shelby
facing the loss of his farm because of debts .
</item 8>

<item 9>
Uncle Tom's Cabin
33 . Jump up ^ Charles Francis Adams , Trans - Atlantic Historical Solidarity : Lectures Delivered before the University of Oxford in Easter and Trinity Terms ,
1913 , 1913 , p. 79 . Jump up ^ Its title was La Case de l'Oncle Tom , ou Sort des nègres esclaves . Its publication was noted in the weekly periodical
Bibliographie de la France ou Journal général de l'Imprimerie et de la Librairie , November 5 , 1853 , p. 723 . See also OCLC 811741 which disagrees as to the
translators name -- perhaps Carion was a pseudonym . Jump up ^ `` Uncle Tom 's Cabin : A 19th - Century Bestseller '' . The University of Alabama . Retrieved
June 14 , 2012 . Jump up ^ Drnovšek , Marjan ( 1998 ) .
</item 9>

<item 10>
Uncle Tom's Cabin
Later , it was translated into almost every major language , including Chinese ( with translator Lin Shu creating the first Chinese translation of an American
novel in 1901 ) and Amharic ( with the 1930 translation created in support of Ethiopian efforts to end the suffering of blacks in that nation ) . The book was
so widely read that Sigmund Freud reported a number of patients with sado - masochistic tendencies who he believed had been influenced by reading about the
whipping of slaves in Uncle Tom 's Cabin . A short article which was published in the oficial newspaper of the Salvadoran government in July 22 , 1853 praised
Harriet Beecher Stowe and her book 's success . Literary significance and criticism As the first widely read political novel in the United States , Uncle Tom 's
Cabin greatly influenced development of not only American literature but also protest literature in general . Later books which owe a large debt to Uncle Tom 's
Cabin include The Jungle by Upton Sinclair and Silent Spring by Rachel Carson . Eliza crosses the Ohio on the cover of Pictures and Stories from Uncle Tom 's
Cabin , Boston : John P. Jewett & Co. , 1853 .
</item 10>

<item 11>
Uncle Tom's Cabin
ISSN 0028 - 4866 Fulltext online at Jstor . Jump up ^ Riss , Arthur . `` Racial Essentialism and Family Values in Uncle Tom 's Cabin . '' American Quarterly
1994 46 ( 4 ) : 513 -- 544 . ISSN 0003 - 0678 Fulltext in JSTOR . ^ Jump up to : Wolff , Cynthia Griffin . `` Masculinity in Uncle Tom 's Cabin , '' American
Quarterly 1995 47 ( 4 ) : 595 -- 618 . ISSN 0003 - 0678 . Fulltext online at JSTOR . ^ Jump up to : Smith ; Jessie Carney ; Images of Blacks in American Culture
: A Reference Guide to Information Sources Greenwood Press . 1988 . Jump up ^ Illustrations , Uncle Tom 's Cabin and American Culture , a Multi-Media Archive .
Retrieved April 18 , 2007 . ^ Jump up to : Edward Rothstein , `` Digging Through the Literary Anthropology of Stowe 's Uncle Tom '' , The New York Times ,
October 23 , 2006 .
</item 11>

<item 12>
Uncle Tom's Cabin
42 . ^ Jump up to : Thomas F. Gossett , `` Review of The Building of Uncle Tom 's Cabin by E. Bruce Kirkham '' , American Literature , Vol. 50 , No. 1 ( March
1978 ) , pp. 123 -- 124 . Jump up ^ Charles Nichols , `` The Origins of Uncle Tom 's Cabin '' , The Phylon Quarterly , Vol. 19 , No. 3 ( 3rd Qtr , 1958 ) , p.
328 . ^ Jump up to : Jane Tompkins , `` Sentimental Power : Uncle Tom 's Cabin and the Politics of Literary History '' Archived December 16 , 2007 , at the
Wayback Machine. , from In Sensational Designs : The Cultural Work of American Fiction , 1790 -- 1860 . New York : Oxford University Press , 1985 , pp. 122 --
146 . Jump up ^ Posner , R. , Public Intellectuals : A Study of Decline , Harvard University Press ( 2002 ) , p. 239 . ISBN 0 - 674 - 00633 - X .
</item 12>

<item 13>
Uncle Tom's Cabin
Convinced the book would be popular , Jewett made the unusual decision ( for the time ) to have six full - page illustrations by Hammatt Billings engraved for
the first printing . Published in book form on March 20 , 1852 , the novel sold 3,000 copies on that day alone , and soon sold out its complete print run . A
number of other editions were soon printed ( including a deluxe edition in 1853 , featuring 117 illustrations by Billings ) . In the first year of publication ,
300,000 copies of Uncle Tom 's Cabin were sold . At that point , however , `` demand came to an unexpected halt ... No more copies were produced for many years
, and if , as is claimed , Abraham Lincoln greeted Stowe in 1862 as ' the little woman who wrote the book that made this great war , ' the work had effectively
been out of print for many years . '' Jewett went out of business , and it was not until Ticknor and Fields put the work back in print in November 1862 that
demand began again to increase .
</item 13>

<item 14>
Uncle Tom's Cabin
Simpson , Princeton University Press , 2001 . External links Wikimedia Commons has media related to Uncle Tom 's Cabin . Wikisource has original text related to
this article : Uncle Tom 's Cabin Uncle Tom 's Cabin on In Our Time at the BBC . University of Virginia Web site `` Uncle Tom 's Cabin and American Culture : A
Multi-Media Archive '' -- edited by Stephen Railton , covers 1830 to 1930 , offering links to primary and bibliographic sources on the cultural background ,
various editions , and public reception of Harriet Beecher Stowe 's influential novel . The site also provides the full text of the book , audio and video clips
, and examples of related merchandising .
</item 14>

<item 15>
Uncle Tom's Cabin
ISSN 1551 - 5486 . ^ Jump up to : Henry Louis Gates , Kwame Anthony Appiah , Africana : Arts and Letters : An A-to - Z Reference of Writers , Musicians , and
Artists of the African American Experience , Running Press , 2005 , p. 544 . ^ Jump up to : Susan Logue , `` Historic Uncle Tom 's Cabin Saved '' , VOA News ,
January 12 , 2006 . Retrieved December 24 , 2011 . Jump up ^ Harriet Beecher Stowe , A Key to Uncle Tom 's Cabin 1853 , p. 42 , in which Stowe states : `` A
last instance parallel with that of Uncle Tom is to be found in the published memoirs of the venerable Josiah Henson ) ... '' This also is cited in Debra J.
Rosenthal , A Routledge Literary Sourcebook on Harriet Beecher Stowe 's Uncle Tom 's Cabin , Routledge , 2003 , pp. 25 -- 26 . Jump up ^ Annys Shin , `` After
buying historic home , Md.
</item 15>

<item 16>
Uncle Tom's Cabin
I. Boston : John P. Jewitt . Retrieved June 14 , 2012 . Jump up ^ Beecher Stowe , Harriet ( 1852 ) . Uncle Tom 's Cabin ; or , Life Among the Lowly. II . Boston
: John P. Jewitt . Retrieved October 29 , 2013 . Jump up ^ Will Kaufman , The Civil War in American Culture , Edinburgh University Press , 2006 , p. 18 . Jump
up ^ Uncle Tom 's Cabin by Harriet Beecher Stowe , Spark Publishers , 2002 , p. 19 , states the novel is about the `` destructive power of slavery and the
ability of Christian love to overcome it ... '' ^ Jump up to : Laurie E. Rozakis , The Complete Idiot 's Guide to American Literature , Alpha Books , 1999 , p.
125 , says one of the book 's main messages is that `` The slavery crisis can only be resolved by Christian love . ''
</item 16>

<item 17>
Uncle Tom's Cabin
In the decade between the publication of Uncle Tom 's Cabin and the start of the American Civil War , between twenty and thirty anti-Tom books were published .
Among these novels are two books titled Uncle Tom 's Cabin As It Is ( one by W.L. Smith and the other by C.H. Wiley ) and a book by John Pendleton Kennedy .
More than half of these anti-Tom books were written by white women , with Simms commenting at one point about the `` Seemingly poetic justice of having the
Northern woman ( Stowe ) answered by a Southern woman . '' Dramatic adaptations George Aiken 's original manuscript for his stage adaptation of Uncle Tom 's
Cabin , 1852 . From the George C. Howard and Family Collection at the Harry Ransom Center . Tom shows Main article : Tom show Even though Uncle Tom 's Cabin was
the best - selling novel of the 19th century , far more Americans of that time saw the story as a stage play or musical than read the book .
</item 17>

<item 18>
Uncle Tom's Cabin
13 . ^ Jump up to : Darryl Lorenzo Wellington , `` Uncle Tom 's Shadow '' , The Nation , December 25 , 2006 . Jump up ^ Smylie , James H. `` Uncle Tom 's Cabin
Revisited : the Bible , the Romantic Imagination , and the Sympathies of Christ . '' American Presbyterians 1995 73 ( 3 ) : 165 -- 175 . ISSN 0886 - 5159 . ^
Jump up to : Bellin , Joshua D. `` Up to Heaven 's Gate , down in Earth 's Dust : the Politics of Judgment in Uncle Tom 's Cabin '' , American Literature 1993
65 ( 2 ) : 275 -- 295 . ISSN 0002 - 9831 Fulltext online at Jstor and Ebsco . ^ Jump up to : Grant , David , `` Uncle Tom 's Cabin and the Triumph of Republican
Rhetoric '' , New England Quarterly 1998 71 ( 3 ) : 429 -- 448 . ISSN 0028 - 4866 Fulltext online at Jstor .
</item 18>

<item 19>
Uncle Tom's Cabin
44 . Jump up ^ Wilmeth , Don B. ( ed . ) , Staging the Nation : Plays from the American Theater , 1787 -- 1909 . Boston : Bedford Books , 1998 , p. 181 . Jump
up ^ Aiken , George L. Uncle Tom 's Cabin . New York : Garland , 1993 . Jump up ^ Gerould , Daniel C. ( ed . ) , American Melodrama . New York : Performing Arts
Journal Publications , 1983 , p. 16 . Jump up ^ Gerould , American Melodrama ( 1983 ) , p. 14 . ^ Jump up to : `` Uncle Tom 's Cabin on Film '' , Uncle Tom 's
Cabin and American Culture , a Multi-Media Archive , University of Virginia , Retrieved April 19 , 2007 ^ Jump up to : `` The First Uncle Tom 's Cabin Film :
Edison - Porter 's ' Slavery Days ' ( 1903 ) '' , Uncle Tom 's Cabin and American Culture , a Multi-Media Archive , University of Virginia , Retrieved April 19
, 2007 .
</item 19>

<item 20>
Uncle Tom's Cabin
Historians are undecided if Lincoln actually said this line , and in a letter that Stowe wrote to her husband a few hours after meeting with Lincoln no mention
of this comment was made . Since then , many writers have credited this novel with focusing Northern anger at the injustices of slavery and the Fugitive Slave
Law and helping to fuel the abolitionist movement . Union general and politician James Baird Weaver said that the book convinced him to become active in the
abolitionist movement . Uncle Tom 's Cabin also created great interest in the United Kingdom . The first London edition appeared in May 1852 and sold 200,000
copies . Some of this interest was because of British antipathy to America . As one prominent writer explained , `` The evil passions which Uncle Tom gratified
in England were not hatred or vengeance ( of slavery ) , but national jealousy and national vanity . We have long been smarting under the conceit of America --
we are tired of hearing her boast that she is the freest and the most enlightened country that the world has ever seen .
</item 20>
=== END ITEM id=6cd0d07e33db482e ===
