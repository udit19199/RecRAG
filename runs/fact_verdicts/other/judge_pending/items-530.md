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

=== ITEM id=206f61ef0f47005a ===
Gold sentences and facts:
Sentence 0: Somatic motor neurons originate in the central nervous system , project their axons to skeletal muscles ( such as the muscles of the limbs , abdominal , and intercostal muscles ) , which are involved in locomotion . The three types of these neurons are the alpha efferent neurons , beta efferent neurons , and gamma efferent neurons . They are called efferent to indicate the flow of information from the central nervous system ( CNS ) to the periphery .
  Fact 0.0: Somatic motor neurons originate in the central nervous system.
  Fact 0.1: Somatic motor neurons project their axons to skeletal muscles.
  Fact 0.2: Examples of those skeletal muscles are the muscles of the limbs, abdominal muscles, and intercostal muscles.
  Fact 0.3: The skeletal muscles that somatic motor neurons project to are involved in locomotion.
  Fact 0.4: There are three types of somatic motor neurons.
  Fact 0.5: The three types are alpha efferent neurons, beta efferent neurons, and gamma efferent neurons.
  Fact 0.6: Somatic motor neurons are called efferent.
  Fact 0.7: The name efferent indicates the flow of information from the central nervous system (CNS) to the periphery.
Sentence 1: The term ' motor neuron ' is usually restricted to the lower motor neurons , the efferent nerves that directly innervate muscles .
  Fact 1.0: The term 'motor neuron' is usually restricted to the lower motor neurons.
  Fact 1.1: Lower motor neurons are the efferent nerves that directly innervate muscles.

Retrieved items:
<item 1>
Motor neuron
Neuromuscular junction ( edit ) The interface between a motor neuron and muscle fiber is a specialized synapse called the neuromuscular junction . Upon adequate
stimulation , the motor neuron releases a flood of acetylcholine ( Ach ) neurotransmitters from the axon terminals from synaptic vesicles bind with the plasma
membrane . The acetylcholine molecules bind to postsynaptic receptors found within the motor end plate . Once two acetylcholine receptors have been bound , an
ion channel is opened and sodium ions are allowed to flow into the cell . The influx of sodium into the cell causes depolarization and triggers a muscle action
potential . T tubules of the sarcolemma are then stimulated to elicit calcium ion release from the sarcoplasmic reticulum . It is this chemical release that
causes the target muscle fiber to contract . In invertebrates , depending on the neurotransmitter released and the type of receptor it binds , the response in
the muscle fiber could be either excitatory or inhibitory . For vertebrates , however , the response of a muscle fiber to a neurotransmitter can only be
excitatory , in other words , contractile .
</item 1>

<item 2>
Motor neuron
, Principles of Anatomy and Physiology ( pp. 305 - 307 , 311 ) . New Jersey : John Wiley & Sons , Inc . ^ Jump up to : Purves D , Augustine GJ , Fitzpatrick D ,
et al. , editors : Neuroscience . 2nd edition , 2001 ( 1 ) ^ Jump up to : Manuel , Marin ; Zytnicki , Daniel ( 2011 ) . `` Alpha , Beta , and Gamma Motoneurons
: Functional Diversity in the Motor System 's Final Pathway '' . Journal of Integrative Neuroscience. 10 ( 03 ) : 243 -- 276 . doi : 10.1142 / S0219635211002786
. ISSN 0219 - 6352 . Sources ( edit ) Sherwood , L. ( 2001 ) . Human Physiology : From Cells to Systems ( 4th ed . ) . Pacific Grove , CA : Brooks - Cole . ISBN
0 - 534 - 37254 - 6 . Marieb , E.N. ; Mallatt , J. ( 1997 ) .
</item 2>

<item 3>
Motor neuron
the command of visceral muscles is disynaptic ( involving two neurons : the general visceral motor neuron located in the CNS , which synapses onto a ganglionic
neuron , located in the PNS , which synapses onto the muscle ) . All vertebrate motor neurons are cholinergic , that is , they release the neurotransmitter
acetylcholine . Parasympathetic ganglionic neurons are also cholinergic , whereas most sympathetic ganglionic neurons are noradrenergic , that is , they release
the neurotransmitter noradrenaline . ( see Table ) Motor neurons in Regenerative medicine ( edit ) Human lower motor neurons can be generated in vitro from
embryonic stem cells and induced pluripotent stem cells . See also ( edit ) Betz cell Central chromatolysis Motor dysfunction Nerve References ( edit ) Jump up
^ Tortora , Gerard ; Derrickson , Bryan ( 2014 ) . Principles of Anatomy & Physiology ( 14th ed . ) . New Jersey : John Wiley & Sons , Inc . pp. 406 , 502 , 541
. ISBN 978 - 1 - 118 - 34500 - 9 .
</item 3>

<item 4>
Motor neuron
Motor neuron - wikipedia Motor neuron Jump to : navigation , search Motor neuron Micrograph of the hypoglossal nucleus showing motor neurons with their
characteristic coarse Nissl substance ( `` tigroid '' cytoplasm ) . H&E - LFB stain . Details Location Ventral horn of the spinal cord , some cranial nerve
nuclei Shape Projection neuron Function Excitatory projection ( to NMJ ) Neurotransmitter UMN to LMN : glutamate ; LMN to NMJ : ACh Presynaptic connections
Primary motor cortex via the Corticospinal tract Postsynaptic connections Muscle fibers and other neurons Identifiers MeSH D009046 NeuroLex ID nifext_103 TA
A14. 2.00. 021 FMA 5867 Anatomical terms of neuroanatomy ( edit on Wikidata ) A motor neuron ( or motoneuron ) is a neuron whose cell body is located in the
motor cortex , brainstem or the spinal cord , and whose axon ( fiber ) projects to the spinal cord or outside of the spinal cord to directly or indirectly
control effector organs , mainly muscles and glands . There are two types of motor neuron -- upper motor neurons and lower motor neurons .
</item 4>

<item 5>
Graph query row:
neuron: Somatic motor neurons
relationship: RELATED_TO
related_entity: Skeletal muscles
type: None
</item 5>

<item 6>
Motor neuron
There are two types of gamma motor neurons : Dynamic - These focus on Bag1 fibers and enhance dynamic sensitivity . Static - These focus on Bag2 fibers and
enhance stretch sensitivity . Regulatory factors of lower motor Neurons Size Principle -- this relates to the of the soma of the motor neuron . This restricts
larger neurons to receive a larger excitatory signal in order to stimulate the muscle fibers it innervates . By reducing unnecessary muscle fiber recruitment ,
the body is able to optimize energy consumption . Persistent Inward Current ( PIC ) -- recent animal study research has shown that constant flow of ions such as
calcium and sodium through channels in the soma and dendrites influence the synaptic input . An alternate way to think of this is that the post-synaptic neuron
is being primed before receiving an impulse . After Hyper - polarization ( AHP ) -- we are all familiar with the idea of hyperpolarization after an action
potential . A trend has been identified that shows slow motor neurons to have more intense AHPs for a longer duration . One way to remember this is that slow
muscle fibers can contract for loner , so it makes since that their corresponding motor neurons fire at a slower rate .
</item 6>

<item 7>
Motor neuron
There are two types of motor neuron -- upper motor neurons and lower motor neurons . Axons from upper motor neurons synapse onto interneurons in the spinal cord
and occasionally directly onto lower motor neurons . The axons from the lower motor neurons are efferent nerve fibers that carry signals from the spinal cord to
the effectors . Types of lower motor neurons are alpha motor neurons , beta motor neurons , and gamma motor neurons . The term ' motor neuron ' is usually
restricted to the lower motor neurons , the efferent nerves that directly innervate muscles . A single motor neuron may innervate many muscle fibres and a
muscle fibre can undergo many action potentials in the time taken for a single muscle twitch . As a result , if an action potential arrives before a twitch has
completed , the twitches can superimpose on one another , either through summation or a tetanic contraction . In summation , the muscle is stimulated
repetitively such that additional action potentials coming from the somatic nervous system arrive before the end of the twitch . The twitches thus superimpose
on one another , leading to a force greater than that of a single twitch .
</item 7>

<item 8>
Motor neuron
The motor neuron and all of the muscle fibers to which it connects is a motor unit . Motor units are split up into 3 categories : Main Article : Motor Unit Slow
( S ) motor units stimulate small muscle fibers , which contract very slowly and provide small amounts of energy but are very resistant to fatigue , so they are
used to sustain muscular contraction , such as keeping the body upright . They gain their energy via oxidative means and hence require oxygen . They are also
called red fibers . Fast fatiguing ( FF ) motor units stimulate larger muscle groups , which apply large amounts of force but fatigue very quickly . They are
used for tasks that require large brief bursts on energy , such as jumping or running . They gain their energy via glycolytic means and hence do n't require
oxygen . They are called white fibers . Fast fatigue - resistant motor units stimulate moderate - sized muscles groups that do n't react as fast as the FF motor
units , but can be sustained much longer ( as implied by the name ) and provide more force than S motor units . These use both oxidative and glycolytic means to
gain energy .
</item 8>

<item 9>
Motor neuron
; Mallatt , J. ( 1997 ) . Human Anatomy ( 2nd ed . ) . Menlo Park , CA : Benjamin / Cummings . ISBN 0 - 8053 - 4068 - 8 . ( hide ) Nervous tissue CNS Tissue
Types Grey matter White matter Projection fibers Association fiber Commissural fiber Lemniscus Funiculus Fasciculus Nerve tract Decussation Commissure Neuropil
Meninges Cell Types Neuronal Pyramidal Purkinje Granule Glial insulating : Myelination : Oligodendrocyte other Astrocyte Radial glial cell Ependymal cells
Tanycyte Microglia PNS General Dorsal Root Ganglion Ramus Ventral Root Ramus Ramus communicans Gray White Autonomic ganglion ( Preganglionic nerve fibers
Postganglionic nerve fibers ) Connective tissues Epineurium Perineurium Endoneurium Nerve fascicle Neuroglia Myelination : Schwann cell Neurilemma Myelin
incisure Node of Ranvier Internodal segment Satellite glial cell Neurons / nerve fibers Parts Soma Axon hillock Axon
</item 9>

<item 10>
Motor neuron
There are three primary categories lower motor neurons , which can be further divided in sub-categories . According to their targets , motor neurons are
classified into three broad categories : Somatic motor neurons Special visceral motor neurons General visceral motor neurons Somatic motor neurons ( edit )
Somatic motor neurons originate in the central nervous system , project their axons to skeletal muscles ( such as the muscles of the limbs , abdominal , and
intercostal muscles ) , which are involved in locomotion . The three types of these neurons are the alpha efferent neurons , beta efferent neurons , and gamma
efferent neurons . They are called efferent to indicate the flow of information from the central nervous system ( CNS ) to the periphery . Alpha motor neurons
innervate extrafusal muscle fibers , which are the main force - generating component of a muscle . Their cell bodies are in the ventral horn of the spinal cord
and they are sometimes called ventral horn cells . A single motor neuron may synapse with 150 muscle fibers on average . The motor neuron and all of the muscle
fibers to which it connects is a motor unit .
</item 10>

<item 11>
Motor neuron
These are found in the spinal cord and appear white from the myelin surrounding axons . While these tracts exist for both efferent and afferent nerves ,
efferent nerves will carry signals down the spinal cord toward their effector target . These tracts also serve as the place of origin for lower motor neurons .
There are seven major white matter motor tracts to be found in the spinal cord and are listed below : Lateral Corticospinal Tract Rubrospinal Tract Lateral
Reticulospinal Tract Vestibulospinal tract Medial Reticulospinal Tract Tectospinal Tract Anterior Corticospinal Tract Lower motor neurons ( edit ) Lower motor
neurons are those that originate in the spinal cord and directly or indirectly innervate effector targets . The target of these neurons varies , but in the
somatic nervous system the target will be some sort of muscle fiber . There are three primary categories lower motor neurons , which can be further divided in
sub-categories .
</item 11>

<item 12>
Brain
Each sensory system begins with specialized receptor cells , such as light - receptive neurons in the retina of the eye , or vibration - sensitive neurons in
the cochlea of the ear . The axons of sensory receptor cells travel into the spinal cord or brain , where they transmit their signals to a first - order sensory
nucleus dedicated to one specific sensory modality . This primary sensory nucleus sends information to higher - order sensory areas that are dedicated to the
same modality . Eventually , via a way - station in the thalamus , the signals are sent to the cerebral cortex , where they are processed to extract the
relevant features , and integrated with signals coming from other sensory systems . Motor control Motor systems are areas of the brain that are involved in
initiating body movements , that is , in activating muscles . Except for the muscles that control the eye , which are driven by nuclei in the midbrain , all the
voluntary muscles in the body are directly innervated by motor neurons in the spinal cord and hindbrain . Spinal motor neurons are controlled both by neural
circuits intrinsic to the spinal cord , and by inputs that descend from the brain .
</item 12>

<item 13>
Motor neuron
Branch of NS Position Neurotransmitter Somatic n / a Acetylcholine Parasympathetic Preganglionic Acetylcholine Parasympathetic Ganglionic Acetylcholine
Sympathetic Preganglionic Acetylcholine Sympathetic Ganglionic Norepinephrine * * Except fibers to sweat glands and certain blood vessels Motor neuron
neurotransmitters General visceral motor neurons ( edit ) These motor neurons indirectly innervate cardiac muscle and smooth muscles of the viscera ( the
muscles of the arteries ) : they synapse onto neurons located in ganglia of the autonomic nervous system ( sympathetic and parasympathetic ) , located in the
peripheral nervous system ( PNS ) , which themselves directly innervate visceral muscles ( and also some gland cells ) . In consequence : the motor command of
skeletal and branchial muscles is monosynaptic ( involving only one motor neuron , respectively , somatic and branchial , which synapses onto the muscle ) .
</item 13>

<item 14>
Motor neuron
New Jersey : John Wiley & Sons , Inc . Jump up ^ Fitzpatrick , D. ( 2001 ) Lower Motor Neuron Circuits and Motor Control : Overview . In D. Purves , G.J.
Augustine , D. Fitzpatrick , et al. ( Ed . ) , Neuroscience . Retrieved from https://www.ncbi.nlm.nih.gov/books/NBK10979/ ^ Jump up to : `` CHAPTER NINE '' .
www.unc.edu . Retrieved 2017 - 12 - 08 . Jump up ^ Silverthorn , Dee Unglaub ( 2010 ) . Human Physiology : An Integrated Approach . Pearson . p. 398 . ISBN 978
- 0 - 321 - 55980 - 7 . ^ Jump up to : Tortora , G.J. , Derrickson , B. ( 2011 ) . Muscular Tissue . In B. Roesch , L. Elfers , K. Trost , et al. ( Ed . ) ,
Principles of Anatomy and Physiology ( pp. 305 - 307 , 311 ) .
</item 14>

<item 15>
Motor neuron
These use both oxidative and glycolytic means to gain energy . In addition to voluntary skeletal muscle contraction , alpha motor neurons also contribute to
muscle tone , the continuous force generated by noncontracting muscle to oppose stretching . When a muscle is stretched , sensory neurons within the muscle
spindle detect the degree of stretch and send a signal to the CNS . The CNS activates alpha motor neurons in the spinal cord , which cause extrafusal muscle
fibers to contract and thereby resist further stretching . This process is also called the stretch reflex . Beta motor neurons innervate intrafusal muscle
fibers of muscle spindles , with collaterals to extrafusal fibres . There are two types of beta motor neurons : Slow Contracting - These innervate extrafusal
fibers . Fast Contracting - These innervate intrafusal fibers . Gamma motor neurons innervate intrafusal muscle fibers found within the muscle spindle . They
regulate the sensitivity of the spindle to muscle stretching . With activation of gamma neurons , intrafusal muscle fibers contract so that only a small stretch
is required to activate spindle sensory neurons and the stretch reflex .
</item 15>

<item 16>
Motor neuron
pp. 1090 -- 1099 . ISBN 978 - 1 - 118 - 34500 - 9 . Jump up ^ Sadler , T. ( 2010 ) . Langman 's medical embryology ( 11th ed . ) . Philadelphia : Lippincott
William & Wilkins . pp. 299 -- 301 . ISBN 978 - 0 - 7817 - 9069 - 7 . ^ Jump up to : Davis - Dusenbery , BN ; Williams , LA ; Klim , JR ; Eggan , K ( February
2014 ) . `` How to make spinal motor neurons '' . Development . 141 ( 3 ) : 491 -- 501 . doi : 10.1242 / dev. 097410 . PMID 24449832 .
</item 16>

<item 17>
Motor neuron
These columns are further explained in the table below . Motor Columns of Spinal Cord Motor Column Location in Spinal Cord Target Median Motor Column Present
entire length Axial muscles Hypaxial Motor Column Thoracic Region Body wall muscles Preganglionic Motor Column Thoracic Region Sympathetic ganglion Laterl Motor
Column Brachial and Lumbar region ( both regions are further divided into medial and lateral domains ) Muscles of the limbs Phrenic Motor Coulmn Cervical Region
Diaphragm Anatomy and Physiology ( edit ) Spinal cord tracts Location of lower motor neurons in spinal cord Upper motor neurons ( edit ) Upper motor neurons
originate in the motor cortex located in the precentral gyrus . The cells that make up the primary motor cortex are Betz cells , which are a type of pyramidal
cell . The axons of these cells descend from the cortex to form the corticospinal tract . White matter Tract ( edit ) White matter tracts are bundles of axons
and serve as means to propagate nerve impulses on a large scale . These are found in the spinal cord and appear white from the myelin surrounding axons .
</item 17>

<item 18>
Motor neuron
Muscle relaxation and inhibition of muscle contraction in vertebrates is obtained only by inhibition of the motor neuron itself . Muscle innervation may
eventually play a role in the maturation of motor activity . This is how muscle relaxants work by acting on the motor neurons that innervate muscles ( by
decreasing their electrophysiological activity ) or on cholinergic neuromuscular junctions , rather than on the muscles themselves . Special visceral motor
neurons ( edit ) These are also known as branchial motor neurons , which are involved in facial expression , mastication , phonation , and swallowing .
Associated cranial nerves are the oculomotor , abducens , trochlear , and hypoglossal nerves .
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
Nature Neuroscience. 15 ( 12 ) : 1636 -- 1644 . doi : 10.1038 / nn. 3242 . ISSN 1097 - 6256 . PMC 3676175 . PMID 23103965 . Jump up ^ Fitzpatrick , D. ( 2001 )
The Primary Motor Cortex : Upper Motor Neurons That Initiate Complex Voluntary Movements . In D. Purves , G.J. Augustine , D. Fitzpatrick , et al. ( Ed . ) ,
Neuroscience . Retrieved from https://www.ncbi.nlm.nih.gov/books/NBK10962/ Jump up ^ Tortora , G.J. , Derrickson , B. ( 2011 ) . The Spinal Cord and Spinal
Nerves . In B. Roesch , L. Elfers , K. Trost , et al. ( Ed . ) , Principles of Anatomy and Physiology ( pp. 443 - 468 ) . New Jersey : John Wiley & Sons , Inc .
Jump up ^ Fitzpatrick , D.
</item 20>
=== END ITEM id=206f61ef0f47005a ===

=== ITEM id=80a30a0176725408 ===
Gold sentences and facts:
Sentence 0: The Regulatory Reform ( Fire Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 .
  Fact 0.0: The Regulatory Reform (Fire Safety) Order 2005 is officially listed as The Regulatory Reform (Fire Safety) Order 2005 S.I. 2005 No. 1541.
  Fact 0.1: The Regulatory Reform (Fire Safety) Order 2005 is a statutory instrument.
  Fact 0.2: The Regulatory Reform (Fire Safety) Order 2005 applies only in England and Wales.
  Fact 0.3: The Regulatory Reform (Fire Safety) Order 2005 places the responsibility on individuals within an organisation to carry out risk assessments.
  Fact 0.4: The risk assessments required by the Regulatory Reform (Fire Safety) Order 2005 identify, manage and reduce the risk of fire.
  Fact 0.5: The Regulatory Reform (Fire Safety) Order 2005 was made into law on 7 June 2005.
  Fact 0.6: The Regulatory Reform (Fire Safety) Order 2005 came into force on 1 October 2006.

Retrieved items:
<item 1>
United Kingdom corporation tax
, HMRC , 2003 . Retrieved 17 April 2007 Jump up ^ Corporation tax reform -- a technical note ( PDF ) Archived 21 February 2007 at the Wayback Machine. , HMRC ,
2004 . Retrieved 17 April 2007 Jump up ^ Finance Act 2002 , HMSO , ISBN 0 - 10 - 542302 - 5 `` Company Taxation Manual '' . HMRC . Retrieved 17 May 2007 . ``
Income and Corporation Taxes Act 1988 '' . HMSO. 1988 . Retrieved 17 May 2007 . `` Taxation of Chargeable Gains Act 1992 '' . HMSO. 1992 . Retrieved 17 May 2007
. `` Capital Allowances Act 2001 '' . HMSO. 2001 . Retrieved 17 May 2007 . Finance Acts ( 1965 -- ) , HMSO .
</item 1>

<item 2>
Sentencing Reform Act
Sentencing Reform Act - Wikipedia Sentencing Reform Act Jump to : navigation , search The Sentencing Reform Act , part of the Comprehensive Crime Control Act of
1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission
. It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law
, `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who
are under the U.S. Marshals Service Witness Protection Program . The act was passed by large majorities in both houses of Congress . References ( edit ) Jump up
^ `` An Overview of the United States Sentencing Commission '' ( PDF ) . United States Sentencing Commission . United States Sentencing Commission . Retrieved 9
August 2011 . Jump up ^ Barry L. Johnson . `` Sentencing Reform Act ( 1984 ) '' . eNotes . Retrieved 9 August 2011 .
</item 2>

<item 3>
Stand-your-ground law
The law was introduced in response to DPP v. Padraig Nally . A person who uses such force as is permitted by section 2 in the circumstances referred to in that
section shall not be liable in tort with respect to any injury , loss or damage arising from the use of such force . The force used is only such as is
reasonable in the circumstances as he or she believes them to be -- ( i ) to protect himself or herself or another person present in the dwelling from injury ,
assault , detention or death caused by a criminal act , ( ii ) to protect his or her property or the property of another person from appropriation , destruction
or damage caused by a criminal act , or ( iii ) to prevent the commission of a crime or to effect , or assist in effecting , a lawful arrest . It does not
matter whether the person using the force had a safe and practicable opportunity to retreat from the dwelling before using the force concerned . This law does
not apply to force used against a member of An Garda Siochána ( Irish Police ) or anyone assisting them , or a person lawfully performing a function authorised
by or under any enactment .
</item 3>

<item 4>
Indian High Courts Act 1861
1994 The Prohibition of Child Marriage Act , 2006 The Scheduled Tribes and Other Traditional Forest Dwellers ( Recognition of Forest Rights ) Act , 2006 Street
Vendors Act , 2014 State Laws Anti-Superstition and Black Magic Act The Bombay Prohibition Act , 1949 Bombay Prohibition ( Gujarat Amendment ) 2009 Chhattisgarh
Food Security Act , 2012 Maharashtra Control of Organised Crime Act The Gujarat Local Authorities Laws ( Amendment ) Bill , 2009 Puducherry Prevention of
Anti-Social Activities Act State Reorganisation Andhra Pradesh Reorganisation Act , 2014 Bihar Reorganisation Act , 2000 Madhya Pradesh Reorganisation Act ,
2000 Punjab Reorganisation Act , 1966 States Reorganisation Act , 1956 Uttar Pradesh Reorganisation Act , 2000 Terrorism Unlawful Activities ( Prevention ) Act
Transport Aircraft Act Motor Vehicles Act , 1988 National Waterways Act , 2016 Inland Vessels Act Metro Railways Act , 1978 Metro Railway Act , 2002
Organisation / Body Chartered Accountants Act , 1949 Companies Act 2013 Gram Nyayalayas Act ,
</item 4>

<item 5>
United Kingdom corporation tax
Finance Acts ( 1965 -- ) , HMSO . From 1998 onwards , consolidation took place , into the Income and Corporation Taxes Act 1988 , the Taxation of Chargeable
Gains Act and the Capital Allowances Act 2001 . `` Reform of corporation tax -- A consultation document '' ( PDF ) . Inland Revenue ( now HMRC ) , and HM
Treasury . August 2002 . Archived from the original ( PDF ) on 6 February 2007 . Retrieved 17 May 2007 . `` Corporation tax reform -- A consultation document ''
( PDF ) . Inland Revenue ( now HMRC ) , and HM Treasury . August 2003 . Archived from the original ( PDF ) on 12 April 2007 . Retrieved 17 May 2007 . ``
Corporation tax reform -- Technical note '' ( PDF ) . Inland Revenue ( now HMRC ) . December 2004 . Archived from the original ( PDF ) on 21 February 2007 .
Retrieved 17 May 2007 . `` Key economic events 1955 -- 1979 '' .
</item 5>

<item 6>
Regulatory Reform (Fire Safety) Order 2005
Fire safety risk assessment : animal premises and stables Fire safety risk assessment : means of escape for disabled people Fire safety risk assessment : open -
air events and venues Fire safety risk assessment : transport premises and facilities Fire safety risk assessment : healthcare premises Fire safety risk
assessment : residential care premises Fire safety risk assessment : theatres , cinemas and similar premises Making your premises safe from fire Fire safety
risk assessment : 5 - step checklist Fire safety risk assessment : factories and warehouses Fire safety risk assessment : large places of assembly Fire safety
risk assessment : small and medium places of assembly Fire safety risk assessment : educational premises Fire safety risk assessment : sleeping accommodation
Fire safety risk assessment : offices and shops See also ( edit ) Fire services in the United Kingdom References ( edit ) Jump up ^ The Regulatory Reform ( Fire
Safety ) Order 2005 , England & Wales Retrieved on 20 March 2014 Jump up ^ The Regulatory Reform ( Fire Safety ) Order 2005 , England & Wales Retrieved on 20
march 2014 Jump up ^ Fire safety law and guidance documents for business Retrieved on 20 march 2014 External links ( edit ) The Regulatory Reform ( Fire Safety
) Order 2005 Retrieved from `` https://en.
</item 6>

<item 7>
Indian High Courts Act 1861
2005 The Foreigners Act , 1946 Repealed Pre-Independence Age of Consent Act , 1891 Caste Disabilities Removal Act , 1850 Criminal Tribes Act Hindu Widows '
Remarriage Act , 1856 English Education Act 1835 Prevention of Seditious Meetings Act , 1907 Post-Independence Anti-Copying Act , 1992 Foreign Exchange
Regulation Act Gift Tax Act , 1958 Illegal Migrants ( Determination by Tribunal ) Act , 1983 Interest Tax Act , 1974 Maintenance of Internal Security Act
Prevention of Terrorism Act , 2002 Terrorist and Disruptive Activities ( Prevention ) Act The Gold ( Control ) Act , 1968 Wealth Tax Act , 1957 Bills Proposed
Foreign Education Providers Bill , 2013 Geospatial Information Regulation Bill Gujarat Control of Organised Crime Act Marriage Laws Amendment Bill Road
Transport and Safety Bill Uniform civil code Lapsed Judges Assets Bill Women 's Reservation Bill Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
United Kingdom corporation tax
^ Jump up to : `` Finance Act 1965 ( c. 25 ) , from UK Statute Law Database '' . UK Statutory Publications Office , Ministry of Justice . Retrieved 9 May 2007 .
Jump up ^ Tax Law Rewrite Archived 18 April 2006 at the Wayback Machine. , Her Majesty 's Revenue and Customs ( HMRC ) . Retrieved 17 April 2007 Jump up ^ ( 1 )
Income and Corporation Taxes Act 1988 ( c. 1 ) , Office of Public Sector Information , responsible for the operation of Her Majesty 's Stationery Office ( HMSO
) , ISBN 0 - 10 - 540188 - 9 Jump up ^ Most income tax rules have been rewritten in the Income Tax ( Earnings and Pensions ) Act 2003 , Income Tax ( Trading and
Other Income ) Act 2005 , and Income Tax Act 2007 . ^ Jump up to : Rates of Corporation Tax ( PDF ) Archived 9 June 2007 at the Wayback Machine. , HMRC .
</item 8>

<item 9>
Indian High Courts Act 1861
1987 Finance Act ( India ) Fiscal Responsibility and Budget Management Act , 2003 Foreign Contribution Regulation Act Foreign Exchange Management Act
Geographical Indications of Goods ( Registration and Protection ) Act , 1999 Government Securities Act , 2006 Indian Contract Act , 1872 Indian Stamp Act , 1899
Insolvency and Bankruptcy Code , 2016 Insurance Act , 1938 Negotiable Instruments Act , 1881 Securities Laws ( Amendment ) Act , 2014 Securitisation and
Reconstruction of Financial Assets and Enforcement of Security Interest Act , 2002 The Competition Act , 2002 The High Denomination Bank Notes ( Demonetisation
) Act , 1978 The Income - tax Act , 1961 Transfer of Property Act 1882 Urban Land ( Ceiling and Regulation ) Act , 1976 Healthcare Central Council of
Homoeopathy Act , 1973 Clinical Establishments ( Registration and Regulation ) Act , 2010 Dentist Act Drugs and Cosmetics Act , 1940 Drugs and Magic Remedies (
Objectionable Advertisements ) Act , 1954 Indian Medical Council Act Mental Health Act , 1987 Narcotic Drugs and Psychotropic Substances Act ,
</item 9>

<item 10>
United Kingdom corporation tax
Other enactments ( edit ) Other main reforms enacted , include : Relief from tax on chargeable gains on disposals of substantial shareholdings in trading
companies and groups ( enacted by Finance Act 2002 ) . Introduction of UK to UK transfer pricing rules , coupled with the merging of the thin capitalisation
rules with the transfer pricing rules ( enacted by Finance Act 2004 ) . Extension of management expenses rules so that companies do not need to be investment
companies to receive them , coupled with a specific rule preventing capital items being deductible as management expenses ( enacted by Finance Act 2004 ) . See
also ( edit ) Taxation in the United Kingdom Corporate tax UK company law Corporation tax in the Republic of Ireland References ( edit ) Jump up ^ `` Archived
copy '' ( PDF ) . Archived from the original ( PDF ) on 6 October 2017 . Retrieved 6 October 2017 . title = HMRC Corporation TaxStatistics 2017 page = 19 quote
= Includes Bank Levy and Bank Surcharge ) ) Jump up ^ `` Gross Domestic Product at market prices : Current price : Seasonally adjusted £ m '' . ^ Jump up to :
`` Finance Act 1965 ( c.
</item 10>

<item 11>
United Kingdom corporation tax
Retrieved 13 April 2007 Jump up ^ Finance Act 1993 ( c. 34 ) , HMSO , ISBN 0 - 10 - 543493 - 0 Retrieved on 9 May 2007 Jump up ^ Finance Act 1994 , HMSO , ISBN
0 - 10 - 540994 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1996 , HMSO , ISBN 0 - 10 - 540896 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1997 ,
HMSO , ISBN 0 - 10 - 541697 - 5 Retrieved on 9 May 2007 ^ Jump up to : Finance Act 1998 , HMSO , ISBN 0 - 10 - 543698 - 4 Retrieved on 9 May 2007 Jump up ^
Company Taxation Manual CTM40750 -- Particular bodies : Lloyd 's underwriting agents , HMRC .
</item 11>

<item 12>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 12>

<item 13>
Regulatory Reform (Fire Safety) Order 2005
wikipedia.org/w/index.php?title=Regulatory_Reform_(Fire_Safety)_Order_2005&oldid=636696481 '' Categories : Fire and rescue in the United Kingdom Statutory
Instruments of the United Kingdom 2005 in British law Talk Contents About Wikipedia Add links This page was last edited on 5 December 2014 , at 01 : 52 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 13>

<item 14>
Central London Property Trust Ltd v High Trees House Ltd
In my opinion , the time has now come for the validity of such a promise to be recognized . The logical consequence , no doubt is that a promise to accept a
smaller sum in discharge of a larger sum , if acted upon , is binding notwithstanding the absence of consideration : and if the fusion of law and equity leads
to this result , so much the better . That aspect was not considered in Foakes v. Beer ( 1884 ) 9 App . Cas. 605 . At this time of day however , when law and
equity have been joined together for over seventy years , principles must be reconsidered in the light of their combined effect . It is to be noticed that in
the Sixth Interim Report of the Law Revision Committee , pars. 35 , 40 , it is recommended that such a promise as that to which I have referred should be
enforceable in law even though no consideration for it has been given by the promisee . It seems to me that , to the extent I have mentioned , that result has
now been achieved by the decisions of the courts .
</item 14>

<item 15>
Regulatory Reform (Fire Safety) Order 2005
Regulatory Reform ( Fire Safety ) Order 2005 - wikipedia Regulatory Reform ( Fire Safety ) Order 2005 Jump to : navigation , search The Regulatory Reform ( Fire
Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in
England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the
risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 . Guidance for Businesses and Organisation is available in the
form of 16 Government Published documents , with general guidance , a 5 - Step Checklist and 12 documents pertaining specifically to a particular type of
business premises . It does not normally apply to domestic premises . Contents ( hide ) 1 Guides 2 See also 3 References 4 External links Guides ( edit ) The
guides available are Do you have paying guests ?
</item 15>

<item 16>
Electric car
the battery Functional safety means and protection against failures Protection of persons against electrical hazards . Risk of fire ( edit ) Main article : plug
- in electric vehicle fire incidents Frontal crash test of a Volvo C30 DRIVe Electric to assess the safety of the battery pack Lithium - ion batteries may
suffer thermal runaway and cell rupture if overheated or overcharged , and in extreme cases this can lead to combustion . Several plug - in electric vehicle
fire incidents have taken place since the introduction of mass - production plug - in electric vehicles in 2008 . Most of them have been thermal runaway
incidents related to their lithium - ion battery packs , and have involved the Zotye M300 EV , Chevrolet Volt , Fisker Karma , BYD e6 , Dodge Ram 1500 Plug - in
Hybrid , Toyota Prius Plug - in Hybrid , Mitsubishi i - MiEV and Outlander P - HEV . As of November 2013 , four post-crash fires associated with the batteries
of all - electric cars -- involving one BYD e6 and three Tesla Model S cars -- have been reported .
</item 16>

<item 17>
United Kingdom corporation tax
In 2002 it introduced a separate 10 % supplementary charge on profits from oil and gas extraction businesses , and Finance Act 2005 contained measures to
accelerate when oil and gas extraction business have to pay tax . Instead of paying their tax in four equal instalments in the seventh , tenth , thirteenth and
sixteenth month after the accounting period starts , they will be required to consolidate their third and fourth payments and pay them in the thirteenth month ,
creating a cash flow advantage for the government. Finance ( No. 2 ) Act 2005 continued measures specifically relating to life assurance companies . When
originally announced ( as Finance ( No. 3 ) Bill 2005 ) Legal & General told the Stock Exchange that £ 300 m had been wiped off its value , and Aviva ( Norwich
Union ) announced that the tax changes would cost its policy holders £ 150 m . Method of charge ( edit ) Powers to collect corporation tax must be passed
annually by parliament , otherwise there is no authority to collect it . The charge for the financial year ( beginning 1 April each year ) is imposed by
successive finance acts .
</item 17>

<item 18>
Indian High Courts Act 1861
2015 National Security Act ( India ) Protection of Women from Domestic Violence Act , 2005 Scheduled Caste and Scheduled Tribe ( Prevention of Atrocities ) Act
, 1989 Education Indian Institutes of Management Act , 2017 Institutes of Technology Act , 1961 National Institutes of Technology Act , 2007 Right of Children
to Free and Compulsory Education Act , 2009 University Grants Commission Act , 1956 Environment Air ( Prevention and Control of Pollution ) Act Biological
Diversity Act , 2002 CAMPA bill Environment Protection Act , 1986 Indian Forest Act , 1927 National Green Tribunal Act Prevention of Cruelty to Animals Act
Protection of Plant Varieties and Farmers ' Rights Act , 2001 Wildlife Protection Act , 1972 Financial Aadhaar ( Targeted Delivery of Financial and other
Subsidies , benefits and services ) Act , 2016 Banking Regulation Act , 1949 Conservation of Foreign Exchange and Prevention of Smuggling Activities Act
Depositories Act The Electricity Act , 2003 Expenditure Tax Act , 1987 Finance Act ( India ) Fiscal Responsibility and Budget Management Act ,
</item 18>

<item 19>
Board of directors
Common law duties of care and skill ( edit ) Traditionally , the level of care and skill which has to be demonstrated by a director has been framed largely with
reference to the non-executive director . In Re City Equitable Fire Insurance Co ( 1925 ) Ch 407 , it was expressed in purely subjective terms , where the court
held that : `` a director need not exhibit in the performance of his duties a greater degree of skill than may reasonably be expected from a person of his
knowledge and experience . '' ( emphasis added ) However , this decision was based firmly in the older notions ( see above ) that prevailed at the time as to
the mode of corporate decision making , and effective control residing in the shareholders ; if they elected and put up with an incompetent decision maker ,
they should not have recourse to complain . However , a more modern approach has since developed , and in Dorchester Finance Co Ltd v Stebbing ( 1989 ) BCLC 498
the court held that the rule in Equitable Fire related only to skill , and not to diligence . With respect to diligence , what was required was : `` such care
as an ordinary man might be expected to take on his own behalf . ''
</item 19>

<item 20>
National Flood Insurance Program
In January 2014 , the United States Senate passed the Homeowner Flood Insurance Affordability Act of 2014 ( S. 1926 ; 113th Congress ) . This bill changed the
process used to alter subsidized premiums and reinstated grandfathering of lower rates ; effectively delaying the increases in flood insurance premiums to
obtain risk - based premiums under Biggert - Waters and spreading the cost of the lost premiums over all of the remaining policy holders . The National Flood
Insurance Program was $24 billion in debt at the beginning of 2014 as a result of Hurricanes Katrina , Rita and Sandy . The passage of the HFIAA described above
has concerned insurance and environmental observers that the delay in implementation of actuarial rates will leave taxpayers exposed to additional losses .
Floodplain status determination appeals and changes ( edit ) Letter of Map Amendment ( edit ) Insufficient map topographic detail or accuracy can result in the
unwarranted determination of Special Flood Hazard Area ( SFHA ) . An application for a Letter of Map Amendment ( LOMA ) uses an Elevation Certificate ( prepared
by a Registered Land Surveyor or Registered Professional Engineer ) to ask FEMA to remove the flood insurance requirement on individual properties .
</item 20>
=== END ITEM id=80a30a0176725408 ===

=== ITEM id=6c197ce942cccef3 ===
Gold sentences and facts:
Sentence 0: The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly .
  Fact 0.0: The Roosevelt Corollary was an addition to the Monroe Doctrine.
  Fact 0.1: President Theodore Roosevelt articulated the Roosevelt Corollary.
  Fact 0.2: Theodore Roosevelt articulated the Roosevelt Corollary in his State of the Union address in 1904.
  Fact 0.3: The Roosevelt Corollary was articulated after the Venezuela Crisis of 1902-03.
  Fact 0.4: The Roosevelt Corollary states that the United States will intervene in conflicts between European countries and Latin American countries.
  Fact 0.5: Under the Roosevelt Corollary, the United States intervenes to enforce legitimate claims of the European powers.
  Fact 0.6: Under the Roosevelt Corollary, the United States intervenes rather than having the Europeans press their claims directly.

Retrieved items:
<item 1>
List of cities in the Americas by year of foundation
Founded in 1498 , by Bartholomew Columbus . 1502 Santa Cruz del Seibo El Seibo Dominican Republic 1504 Azua de Compostela Azua Dominican Republic 1504 Santiago
de los Caballeros Santiago Dominican Republic 1505 Cotuí Sánchez Ramírez Dominican Republic 1506 Salvaleón de Higüey La Altagracia Dominican Republic 1508 Bonao
Monseñor Nouel Dominican Republic 1508 Caparra Puerto Rico United States First city founded by Europeans , although not continuously inhabited , in the United
States . Abandoned in 1521 with the removal of the capital to San Juan . 1510 Santa Maria la Antigua del Darien Urabá Colombia First city founded by Europeans
on the continent of South America . 1510 Nombre de Dios Colon Panama Oldest continuously inhabited European established settlement in Panama . 1511 Baracoa
Guantánamo Cuba Oldest continuously inhabited European established settlement in Cuba , former capital of Cuba .
</item 1>

<item 2>
Roosevelt Corollary
Econ Journal Watch , 4 ( 1 ) , 3 - 45 . Glickman , Robert Jay . Norteamérica vis - à - vis Hispanoamérica : ¿ opposición o asociación ? Toronto : Canadian
Academy of the Arts , 2005 . ISBN 0 - 921907 - 09 - 5 . Meiertöns , Heiko ( 2010 ) The Doctrines of US Security Policy - An Evaluation under International Law ,
Cambridge University Press , ISBN 978 - 0 - 521 - 76648 - 7 . Mitchell , Nancy . The Danger of Dreams : German and American Imperialism in Latin America ( 1999
) , Mitchener , Kris James , and Marc Weidenmier . `` Empire , public goods , and the Roosevelt Corollary . '' Journal of Economic History ( 2005 ) 64 # 5 pp
658 + Rabe , Stephen G. `` Theodore Roosevelt , the Panama Canal and the Roosevelt Corollary : Sphere of Influence Diplomacy , '' ch 16 in Serge Ricard , ed.
</item 2>

<item 3>
Roosevelt Corollary
The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the
Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries
to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly . Roosevelt tied his policy to the Monroe
Doctrine , and it was also consistent with his foreign policy included in his Big Stick Diplomacy . Roosevelt stated that in keeping with the Monroe Doctrine ,
the United States was justified in exercising `` international police power '' to put an end to chronic unrest or wrongdoing in the Western Hemisphere . While
the Monroe Doctrine had sought to prevent European intervention , the Roosevelt Corollary was used to justify US intervention throughout the hemisphere . In
1934 , President Franklin D. Roosevelt renounced interventionism and established his Good Neighbor policy for the Western Hemisphere .
</item 3>

<item 4>
Roosevelt Corollary
In 1934 , Franklin D. Roosevelt further renounced interventionism and established his `` Good Neighbor policy '' that led to the annulment of the Platt
Amendment by the Treaty of Relations with Cuba in 1934 , and the negotiation of compensation for Mexico 's nationalization of foreign - owned oil assets in 1938
. Indeed , leaving unchallenged the emergence of dictatorships like that of Fulgencio Batista in Cuba , Rafael Leonidas Trujillo in the Dominican Republic ,
Anastasio Somoza in Nicaragua , and François Duvalier in Haiti were each considered to be `` Frankenstein dictators '' due to the mishandlings of the American
occupations in the countries . The era of the Good Neighbor Policy ended with the ramp - up of the Cold War in 1945 , as the United States felt there was a
greater need to protect the western hemisphere from Soviet influence . In 1954 , Secretary of State John Foster Dulles invoked the Monroe Doctrine and the
Roosevelt Corollary at the Tenth Pan-American Conference in Caracas , denouncing the intervention of Soviet Communism in Guatemala .
</item 4>

<item 5>
Roosevelt Corollary
Contents ( hide ) 1 Use 1.1 Shift to the `` Good Neighbor '' policy 2 Criticism 3 See also 4 References 5 Bibliography Use ( edit ) See also : Overseas
interventions of the United States The Roosevelt Corollary was an addition to the Monroe Doctrine ; however , it could be seen as a departure . While the Monroe
Doctrine said European countries should stay out of Latin America , the Roosevelt Corollary took this further to say he had the right to exercise military force
in Latin American countries to keep European countries out . Historian Walter LaFeber wrote ( Roosevelt ) essentially turns the Monroe Doctrine on its head and
toes says the Europeans should stay out , but the United States has the right , under the doctrine , to go in to exercise police power to keep the Europeans out
of the way .
</item 5>

<item 6>
Roosevelt Corollary
Latin America -- United States relations Retrieved from `` https://en.wikipedia.org/w/index.php?title=Roosevelt_Corollary&oldid=815269793 '' Categories :
Foreign policy doctrines of the United States Hegemony Banana Wars Presidency of Theodore Roosevelt History of the United States ( 1865 -- 1918 ) History of
United States expansionism 1904 in international relations 1904 in the United States Hidden categories : CS1 errors : dates Use dmy dates from March 2011 Talk
Contents About Wikipedia Deutsch Español Esperanto Euskara Français 贛 語 한국어 Bahasa Indonesia Italiano Polski Português Edit links This page was last edited on
13 December 2017 , at 20 : 57 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site
, you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization .
About Wikipedia
</item 6>

<item 7>
Cuban War of Independence
Joseph E. Wisan wrote in an essay titled `` The Cuban Crisis As Reflected In The New York Press '' , published in `` American Imperialism '' in 1898 : `` In the
opinion of the writer , the Spanish -- American War would not have occurred had not the appearance of Hearst in New York journalism precipitated a bitter battle
for newspaper circulation . '' It has also been argued that the main reason the United States entered the war was its failed attempt to purchase Cuba from Spain
. Further information : Propaganda of the Spanish -- American War Hostilities started hours after the declaration of war when a contingent of US Navy ships
under Admiral William T. Sampson blockaded several Cuban ports . The Americans decided to invade Cuba and to start in Oriente , where the Cubans had almost
absolute control . They cooperated by establishing a beachhead and protecting the U.S. landing in Daiquiri . The first U.S. objective was to capture the city of
Santiago de Cuba in order to destroy Linares ' army and Cervera 's fleet .
</item 7>

<item 8>
American entry into World War I
This sentiment played a major role in arousing fear of Germany , and suspicions regarding everyone of German descent who could not `` prove '' 100 % loyalty .
Preparedness movement ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template message ) Main article :
Preparedness Movement By 1915 , Americans were paying much more attention to the war . The sinking of the Lusitania had a strong effect on public opinion
because of the deaths of American civilians . That year , a strong `` Preparedness '' movement emerged . Proponents argued that the United States needed to
immediately build up strong naval and land forces for defensive purposes ; an unspoken assumption was that America would fight sooner or later .
</item 8>

<item 9>
Roosevelt Corollary
Serge Ricard of the University of Paris goes even further , stating that the Roosevelt Corollary was not merely an addendum to the earlier Monroe Doctrine ,
through which the U.S. pledged to protect the Americas from European imperialist interventions . Rather , the Roosevelt Corollary was `` an entirely new
diplomatic tenet that epitomized his ' big stick ' approach to foreign policy . '' In other words , while the Monroe Doctrine sought to bar entry to the
European empires , the Roosevelt Corollary announced the United States intention to take their place . See also ( edit ) International relations portal
Government of the United States portal United States portal Wikisource has original text related to this article : Roosevelt Corollary History of the United
States ( 1865 -- 1918 ) United States territorial acquisitions New Imperialism Dollar Diplomacy Big Stick ideology Drago Doctrine Bush Doctrine References (
edit ) Jump up ^ Theodore Roosevelt , 26th President . Prod . David Grubin . By David Grubin and Geoffrey C. Ward . Perf . Walter LaFeber . David Grubin
Productions , Inc. , 1996 .
</item 9>

<item 10>
American entry into World War I
To make the conflict seem like a better idea , he painted the conflict idealistically , stating that the war would `` make the world safe for democracy '' and
later that it would be a `` war to end war '' . The United States had a moral responsibility to enter the war , Wilson proclaimed . The future of the world was
being determined on the battlefield , and American national interest demanded a voice . Wilson 's definition of the situation won wide acclaim , and , indeed ,
has shaped America 's role in world and military affairs ever since . Wilson believed that if the Central Powers won , the consequences would be bad for the
United States . Germany would have dominated the continent and perhaps would gain control of the seas as well . Latin America could well have fallen under
Berlin 's control . The dream of spreading democracy , liberalism , and independence would have been shattered . On the other hand , if the Allies had won
without help , there was a danger they would carve up the world without regard to American commercial interests . They were already planning to use government
subsidies , tariff walls , and controlled markets to counter the competition posed by American businessmen .
</item 10>
=== END ITEM id=6c197ce942cccef3 ===
