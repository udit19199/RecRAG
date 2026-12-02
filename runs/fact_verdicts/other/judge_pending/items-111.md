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

=== ITEM id=a93e21263aec39ad ===
Gold sentences and facts:
Sentence 0: It houses the temporal lobes of the brain and the pituitary gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of the temporal bone .
  Fact 0.0: The structure houses the temporal lobes of the brain and the pituitary gland.
  Fact 0.1: A middle fossa craniotomy is one means to surgically remove acoustic neuromas.
  Fact 0.2: Acoustic neuromas are also called vestibular schwannomas.
  Fact 0.3: Acoustic neuromas grow within the internal auditory canal of the temporal bone.

Retrieved items:
<item 1>
Brain
For example , primates have brains 5 to 10 times larger than the formula predicts . Predators tend to have larger brains than their prey , relative to body size
. The main subdivisions of the embryonic vertebrate brain , which later differentiate into the forebrain , midbrain and hindbrain . All vertebrate brains share
a common underlying form , which appears most clearly during early stages of embryonic development . In its earliest form , the brain appears as three swellings
at the front end of the neural tube ; these swellings eventually become the forebrain , midbrain , and hindbrain ( the prosencephalon , mesencephalon , and
rhombencephalon , respectively ) . At the earliest stages of brain development , the three areas are roughly equal in size . In many classes of vertebrates ,
such as fish and amphibians , the three parts remain similar in size in the adult , but in mammals the forebrain becomes much larger than the other parts , and
the midbrain becomes very small . The brains of vertebrates are made of very soft tissue . Living brain tissue is pinkish on the outside and mostly white on the
inside , with subtle variations in color .
</item 1>

<item 2>
Middle cranial fossa
It transmits to the orbital cavity the oculomotor , the trochlear , the ophthalmic division of the trigeminal , and the abducent nerves , some filaments from
the cavernous plexus of the sympathetic , and the orbital branch of the middle meningeal artery ; and from the orbital cavity a recurrent branch from the
lacrimal artery to the dura mater , and the ophthalmic veins . Behind the medial end of the superior orbital fissure is the foramen rotundum , for the passage
of the maxillary nerve . Behind and lateral to the foramen rotundum is the foramen ovale , which transmits the mandibular nerve , the accessory meningeal artery
, and the lesser superficial petrosal nerve . Medial to the foramen ovale is the foramen Vesalii , which varies in size in different individuals , and is often
absent ; when present , it opens below at the lateral side of the scaphoid fossa , and transmits a small vein .
</item 2>

<item 3>
Middle cranial fossa
IV , V1 , VI ) to Pterygopalatine fossa : foramen rotundum ( CN - V2 ) pterygoid canal to Infratemporal fossa : foramen ovale ( CN - V3 ) foramen spinosum /
carotid canal other : foramen lacerum hiatus for greater petrosal nerve hiatus for lesser petrosal nerve sphenoidal emissary foramen Posterior cranial fossa
internal auditory meatus / facial canal / stylomastoid foramen ( CN - VII , VIII ) jugular foramen ( CN - IX , X ,
</item 3>

<item 4>
Middle cranial fossa
On the anterior surface of the petrous portion of the temporal bone are seen the eminence caused by the projection of the superior semicircular canal ; in front
of and a little lateral to this a depression corresponding to the roof of the tympanic cavity ; the groove leading to the hiatus of the facial canal , for the
transmission of the greater superficial petrosal nerve and the petrosal branch of the middle meningeal artery ; beneath it , the smaller groove , for the
passage of the lesser superficial petrosal nerve ; and , near the apex of the bone , the depression for the semilunar ganglion and the orifice of the carotid
canal . See also ( edit ) Anterior cranial fossa Posterior cranial fossa References ( edit ) This article incorporates text in the public domain from the 20th
edition of Gray 's Anatomy ( 1918 ) Jump up ^ Mancall , Elliott L. ; Brock , David G. , eds. ( 2011 ) . `` Cranial Fossae '' . Gray 's Clinical Anatomy .
Elsevier Health Sciences . p. 154 . ISBN 9781437735802 .
</item 4>

<item 5>
Brain
Thousands of distinguishable areas can be identified within the vertebrate brain based on fine distinctions of neural structure , chemistry , and connectivity .
Although the same basic components are present in all vertebrate brains , some branches of vertebrate evolution have led to substantial distortions of brain
geometry , especially in the forebrain area . The brain of a shark shows the basic components in a straightforward way , but in teleost fishes ( the great
majority of existing fish species ) , the forebrain has become `` everted '' , like a sock turned inside out . In birds , there are also major changes in
forebrain structure . These distortions can make it difficult to match brain components from one species with those of another species . The main anatomical
regions of the vertebrate brain , shown for shark and human . The same parts are present , but they differ greatly in size and shape . Here is a list of some of
the most important vertebrate brain components , along with a brief description of their functions as currently understood : See also : List of regions in the
human brain The medulla , along with the spinal cord , contains many small nuclei involved in a wide variety of sensory and involuntary motor functions such as
vomiting , heart rate and digestive processes .
</item 5>

<item 6>
Middle cranial fossa
Behind the tuberculum sellæ is a deep depression , the sella turcica , containing the fossa hypophyseos , which lodges the hypophysis , and presents on its
anterior wall the middle clinoid processes . The sella turcica is bounded posteriorly by a quadrilateral plate of bone , the dorsum sellae , the upper angles of
which are surmounted by the posterior clinoid processes : these afford attachment to the tentorium cerebelli , and below each is a notch for the abducent nerve
. On either side of the sella turcica is the carotid groove , which is broad , shallow , and curved somewhat like the italic letter f . It begins behind at the
foramen lacerum , and ends on the medial side of the anterior clinoid process , where it is sometimes converted into a foramen ( carotico - clinoid ) by the
union of the anterior with the middle clinoid process ; posteriorly , it is bounded laterally by the lingula . This groove lodges the cavernous sinus and the
internal carotid artery , the latter being surrounded by a plexus of sympathetic nerves .
</item 6>

<item 7>
Brain
The basal ganglia are a group of interconnected structures in the forebrain . The primary function of the basal ganglia appears to be action selection : they
send inhibitory signals to all parts of the brain that can generate motor behaviors , and in the right circumstances can release the inhibition , so that the
action - generating systems are able to execute their actions . Reward and punishment exert their most important neural effects by altering connections within
the basal ganglia . The olfactory bulb is a special structure that processes olfactory sensory signals and sends its output to the olfactory part of the pallium
. It is a major brain component in many vertebrates , but is greatly reduced in humans and other primates ( whose senses are dominated by information acquired
by sight rather than smell ) . Mammals The most obvious difference between the brains of mammals and other vertebrates is in terms of size . On average , a
mammal has a brain roughly twice as large as that of a bird of the same body size , and ten times as large as that of a reptile of the same body size . Size ,
however , is not the only difference : there are also substantial differences in shape .
</item 7>

<item 8>
Middle cranial fossa
Middle cranial fossa - wikipedia Middle cranial fossa Jump to : navigation , search Middle cranial fossa Base of the skull . Upper surface . ( Middle cranial
fossa is the centermost of the three indentations , in pink and yellow . ) Details Identifiers Latin fossa cranii media TA A02. 1.00. 049 FMA 54369 Anatomical
terminology ( edit on Wikidata ) The middle cranial fossa , deeper than the anterior cranial fossa , is narrow medially and widens laterally to the sides of the
skull . It is separated from the posterior fossa by the clivus and the petrous crest . It is bounded in front by the posterior margins of the lesser wings of
the sphenoid bone , the anterior clinoid processes , and the ridge forming the anterior margin of the chiasmatic groove ; behind , by the superior angles of the
petrous portions of the temporal bones and the dorsum sellæ ; laterally by the temporal squamæ , sphenoidal angles of the parietals , and greater wings of the
sphenoid .
</item 8>

<item 9>
Middle cranial fossa
Lateral parts ( edit ) The lateral parts of the middle fossa are of considerable depth , and support the temporal lobes of the brain . They are marked by
depressions for the brain convolutions and traversed by furrows for the anterior and posterior branches of the middle meningeal vessels . These furrows begin
near the foramen spinosum , and the anterior runs forward and upward to the sphenoidal angle of the parietal , where it is sometimes converted into a bony canal
; the posterior runs lateralward and backward across the temporal squama and passes on to the parietal near the middle of its lower border . The following
apertures are also to be seen . In front is the superior orbital fissure , bounded above by the small wing , below , by the great wing , and medially , by the
body of the sphenoid ; it is usually completed laterally by the orbital plate of the frontal bone .
</item 9>

<item 10>
Brain
The superior colliculus is part of the midbrain . The pallium is a layer of gray matter that lies on the surface of the forebrain and is the most complex and
most recent evolutionary development of the brain as an organ . In reptiles and mammals , it is called the cerebral cortex . Multiple functions involve the
pallium , including smell and spatial memory . In mammals , where it becomes so large as to dominate the brain , it takes over functions from many other brain
areas . In many mammals , the cerebral cortex consists of folded bulges called gyri that create deep furrows or fissures called sulci . The folds increase the
surface area of the cortex and therefore increase the amount of gray matter and the amount of information that can be stored and processed . The hippocampus ,
strictly speaking , is found only in mammals . However , the area it derives from , the medial pallium , has counterparts in all vertebrates . There is evidence
that this part of the brain is involved in complex events such as spatial memory and navigation in fishes , birds , reptiles , and mammals . The basal ganglia
are a group of interconnected structures in the forebrain .
</item 10>

<item 11>
Brain
At the next stage , the forebrain splits into two vesicles called the telencephalon ( which will contain the cerebral cortex , basal ganglia , and related
structures ) and the diencephalon ( which will contain the thalamus and hypothalamus ) . At about the same time , the hindbrain splits into the metencephalon (
which will contain the cerebellum and pons ) and the myelencephalon ( which will contain the medulla oblongata ) . Each of these areas contains proliferative
zones where neurons and glial cells are generated ; the resulting cells then migrate , sometimes for long distances , to their final positions . Once a neuron
is in place , it extends dendrites and an axon into the area around it . Axons , because they commonly extend a great distance from the cell body and need to
reach specific targets , grow in a particularly complex way . The tip of a growing axon consists of a blob of protoplasm called a growth cone , studded with
chemical receptors .
</item 11>

<item 12>
Brain
Size , however , is not the only difference : there are also substantial differences in shape . The hindbrain and midbrain of mammals are generally similar to
those of other vertebrates , but dramatic differences appear in the forebrain , which is greatly enlarged and also altered in structure . The cerebral cortex is
the part of the brain that most strongly distinguishes mammals . In non-mammalian vertebrates , the surface of the cerebrum is lined with a comparatively simple
three - layered structure called the pallium . In mammals , the pallium evolves into a complex six - layered structure called neocortex or isocortex . Several
areas at the edge of the neocortex , including the hippocampus and amygdala , are also much more extensively developed in mammals than in other vertebrates .
The elaboration of the cerebral cortex carries with it changes to other brain areas . The superior colliculus , which plays a major role in visual control of
behavior in most vertebrates , shrinks to a small size in mammals , and many of its functions are taken over by visual areas of the cerebral cortex .
</item 12>

<item 13>
Middle cranial fossa
wikipedia.org/w/index.php?title=Middle_cranial_fossa&oldid=808415657 '' Categories : Wikipedia articles incorporating text from the 20th edition of Gray 's
Anatomy ( 1918 ) Skull Hidden categories : Medicine infobox template using GraySubject or GrayPage Talk Contents About Wikipedia Deutsch فارسی Polski Edit links
This page was last edited on 2 November 2017 , at 18 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 13>

<item 14>
Middle cranial fossa
It is traversed by the squamosal , sphenoparietal , sphenosquamosal , and sphenopetrosal sutures . It houses the temporal lobes of the brain and the pituitary
gland . A middle fossa craniotomy is one means to surgically remove acoustic neuromas ( vestibular schwannoma ) growing within the internal auditory canal of
the temporal bone . Middle cranial fossa surgical anatomy as demonstrated in a right cadaver temporal bone by Dr Jack M Kartush - view from above . Contents (
hide ) 1 Middle part 2 Lateral parts 3 See also 4 References 5 Additional images 6 External links Middle part ( edit ) The middle part of the fossa presents ,
in front , the chiasmatic groove and tuberculum sellae ; the chiasmatic groove ends on either side at the optic foramen , which transmits the optic nerve and
ophthalmic artery to the orbital cavity . Behind the optic foramen the anterior clinoid process is directed backward and medialward and gives attachment to the
tentorium cerebelli .
</item 14>

<item 15>
Brain
Brain - wikipedia Brain Jump to : navigation , search This article is about the brains of all types of animals , including humans . For information specific to
the human brain , see Human brain . For other uses , see Brain ( disambiguation ) and Brains ( disambiguation ) . Not to be confused with Brane . Brain A
chimpanzee brain Identifiers MeSH D001921 NeuroNames 21 TA A14. 1.03. 001 FMA 50801 Anatomical terminology ( edit on Wikidata ) The brain is an organ that
serves as the center of the nervous system in all vertebrate and most invertebrate animals . The brain is located in the head , usually close to the sensory
organs for senses such as vision . The brain is the most complex organ in a vertebrate 's body . In a human , the cerebral cortex contains approximately 15 --
33 billion neurons , each connected by synapses to several thousand other neurons . These neurons communicate with one another by means of long protoplasmic
fibers called axons , which carry trains of signal pulses called action potentials to distant parts of the brain or body targeting specific recipient cells .
</item 15>

<item 16>
Brain
Removal of the cerebellum does not prevent an animal from doing anything in particular , but it makes actions hesitant and clumsy . This precision is not built
- in , but learned by trial and error . The muscle coordination learned while riding a bicycle is an example of a type of neural plasticity that may take place
largely within the cerebellum. 10 % of the brain 's total volume consists of the cerebellum and 50 % of all neurons are held within its structure . The optic
tectum allows actions to be directed toward points in space , most commonly in response to visual input . In mammals it is usually referred to as the superior
colliculus , and its best - studied function is to direct eye movements . It also directs reaching movements and other object - directed actions . It receives
strong visual inputs , but also inputs from other senses that are useful in directing actions , such as auditory input in owls and input from the
thermosensitive pit organs in snakes . In some primitive fishes , such as lampreys , this region is the largest part of the brain . The superior colliculus is
part of the midbrain .
</item 16>

<item 17>
Brain
Vertebrate brains are surrounded by a system of connective tissue membranes called meninges that separate the skull from the brain . Blood vessels enter the
central nervous system through holes in the meningeal layers . The cells in the blood vessel walls are joined tightly to one another , forming the blood --
brain barrier , which blocks the passage of many toxins and pathogens ( though at the same time blocking antibodies and some drugs , thereby presenting special
challenges in treatment of diseases of the brain ) . Neuroanatomists usually divide the vertebrate brain into six main regions : the telencephalon ( cerebral
hemispheres ) , diencephalon ( thalamus and hypothalamus ) , mesencephalon ( midbrain ) , cerebellum , pons , and medulla oblongata . Each of these areas has a
complex internal structure . Some parts , such as the cerebral cortex and the cerebellar cortex , consist of layers that are folded or convoluted to fit within
the available space . Other parts , such as the thalamus and hypothalamus , consist of clusters of many small nuclei .
</item 17>

<item 18>
Brain
The pons lies in the brainstem directly above the medulla . Among other things , it contains nuclei that control often voluntary but simple acts such as sleep ,
respiration , swallowing , bladder function , equilibrium , eye movement , facial expressions , and posture . The hypothalamus is a small region at the base of
the forebrain , whose complexity and importance belies its size . It is composed of numerous small nuclei , each with distinct connections and neurochemistry .
The hypothalamus is engaged in additional involuntary or partially voluntary acts such as sleep and wake cycles , eating and drinking , and the release of some
hormones . The thalamus is a collection of nuclei with diverse functions : some are involved in relaying information to and from the cerebral hemispheres ,
while others are involved in motivation . The subthalamic area ( zona incerta ) seems to contain action - generating systems for several types of ``
consummatory '' behaviors such as eating , drinking , defecation , and copulation . The cerebellum modulates the outputs of other brain systems , whether motor
related or thought related , to make them certain and precise .
</item 18>

<item 19>
Middle cranial fossa
Lateral to the foramen ovale is the foramen spinosum , for the passage of the middle meningeal vessels , and a recurrent branch from the mandibular nerve .
Medial to the foramen ovale is the foramen lacerum ; in the fresh state the lower part of this aperture is filled up by a layer of fibrocartilage , while its
upper and inner parts transmit the internal carotid artery surrounded by a plexus of sympathetic nerves . The nerve of the pterygoid canal and a meningeal
branch from the ascending pharyngeal artery pierce the layer of fibrocartilage .
</item 19>

<item 20>
Middle cranial fossa
p. 154 . ISBN 9781437735802 . Additional images ( edit ) Middle cranial fossa at human foetus Base of skull Middle cranial fossa Middle cranial fossa Middle
cranial fossa External links ( edit ) Wikimedia Commons has media related to Middle cranial fossa . Anatomy photo : 22 : os - 0802 at the SUNY Downstate Medical
Center Compound structures of skull Neurocranium Calvaria Diploë Asterion Pterion Stephanion Inion Bregma Lambda Fossae anterior middle posterior cranial cavity
Base of skull Fontanelle anterior posterior sphenoidal mastoid Facial skeleton Nasion Gonion Both dacryon zygomatic arch temporal fossa infratemporal fossa
pterygomaxillary fissure pterygopalatine fossa Foramina of the skull ( and canals , fissures , meatus , and hiatus ) Anterior cranial fossa to Orbit : ethmoidal
foramina anterior posterior to Nasal cavity : olfactory foramina ( CN - I ) foramen cecum Middle cranial fossa to Orbit : optic canal ( CN - II ) superior
orbital fissure ( CN - III ,
</item 20>
=== END ITEM id=a93e21263aec39ad ===

=== ITEM id=cf02d836e3136f73 ===
Gold sentences and facts:
Sentence 0: The new season of The Little Couple premiered on September 19 , 2017 .
  Fact 0.0: A new season of The Little Couple premiered on September 19, 2017.

Retrieved items:
<item 1>
The Little Couple
2012 ) Anderson ( March 20 , 2012 ) Episodes ( edit ) Season Episodes Originally aired First aired Last aired 14 May 26 , 2009 August 4 , 2009 18 October 27 ,
2009 February 23 , 2010 19 June 1 , 2010 December 7 , 2010 24 May 31 , 2011 November 1 , 2011 5 35 March 20 , 2012 October 15 , 2013 6 16 March 4 , 2014 June 17
, 2014 7 12 December 2 , 2014 June 30 , 2015 8 10 January 5 , 2016 March 8 , 2016 Season 1 ( 2009 ) ( edit ) No. in series No. in season Title Original air date
0 0 `` Little People : Just Married '' January 19 , 2009 ( 2009 - 01 - 19 ) Bill Klein and Jennifer Arnold are introduced in this one - hour special following
them before , during , and after their wedding .
</item 1>

<item 2>
References document *The Little Couple*’s early coverage, TLC’s third-season renewal, the couple’s custom home, and their 2013 adoption. The show later set
ratings records and reached its 100th episode; articles also covered Jen Arnold’s cancer diagnosis and a positive health update.
</item 2>

<item 3>
*The Little Couple* aired eight seasons from May 2009 to March 2016, with episode counts of 14, 18, 19, 24, 35, 16, 12, and 10. Season 5 ran from March 2012 to
October 2013. A January 2009 one-hour special, “Little People: Just Married,” followed Bill Klein and Jennifer Arnold before, during, and after their wedding.
</item 3>

<item 4>
The Little Couple
15 125 `` Jen 's Big 4 - 0 '' June 10 , 2014 ( 2014 - 06 - 10 ) 2.90 Jen gets ready to turn 40 and thinks the family are going to the beach in Galveston , Texas
, but Bill has a surprise in store for her milestone birthday . 16 126 `` I Do ... Again '' June 17 , 2014 ( 2014 - 06 - 17 ) 3.06 Bill reveals the vow renewal
he has been planning and high winds put the ceremony in jeopardy . Season 7 ( 2014 -- 15 ) ( edit ) No. in season No. in series Title Original air date U.S.
viewers ( million ) 127 `` Have a Little Faith '' December 2 , 2014 ( 2014 - 12 - 02 ) 2.61 Will and Zoey are baptized in Florida . Later , the family takes a
trip to Washington , D.C.
</item 4>

<item 5>
Episodes 16–19 of *The Little Couple* aired weekly from October 27 to November 17, 2009. Jen practices pitching before she and Bill throw out the first pitch at
an Astros game; Bill seeks training for mischievous Rocky while Jen considers adopting another dog; the couple compete to catch the bigger fish in Orlando; and
they travel to New York to discuss skeletal dysplasia on *The Dr. Oz Show*, growing nervous about appearing on camera.
</item 5>

<item 6>
The Little Couple
The Little Couple - wikipedia The Little Couple Jump to : navigation , search The Little Couple Genre Reality Starring Bill Klein Jennifer Arnold - Klein
William Rijin Klein Zoey Nidhi Klein Country of origin United States Original language ( s ) English No. of seasons 8 No. of episodes 134 Production Executive
producer ( s ) Eric Schotz Ruth Rivin Melissa Tallerine Producer ( s ) Elizabeth Massie Oliver Oertel Sonya Gay Bourn Editor ( s ) Adrian Herrera Paul Yates
Ryan Ely Scott Reynolds Camera setup Multiple Running time 22 to 24 minutes Production company ( s ) LMNO Productions Release Original network TLC Picture
format 480i ( SDTV ) 1080i ( HDTV ) Original release May 26 , 2009 ( 2009 - 05 - 26 ) -- present External links Website www.thelittlecouple.net The Little
Couple is an American reality television series on TLC that debuted May 26 , 2009 . The series features Bill Klein , a businessman , and Dr. Jennifer Arnold , a
neonatologist , who both have skeletal dysplasia .
</item 6>

<item 7>
The Little Couple
Arnold is a neonatologist who works at the Texas Children 's Hospital , and Klein is a medical supplies and telemarketing businessman . They were originally
introduced in a one - hour TLC special , Little People : Just Married . Season 1 of the show premiered on May 26 , 2009 . Season 2 premiered on October 27 ,
2009 . On February 22 , 2010 , TLC renewed The Little Couple for a third season consisting of 20 episodes . The mid-season finale aired after 9 episodes on July
27 , 2010 , and season 3 returned on October 12 , 2010 . It was announced on Facebook that the show would be returning for its 4th season on May 31 , 2011 .
Again , the season was split , with the second half of season 4 premiering on September 27 , 2011 . In February 2012 , Klein opened Rocky&Maggie in Rice Village
Houston . named after their pets Chihuahua Rocky and rescue mutt terrier Maggie . Arnold 's mother Judy manages the store .
</item 7>

<item 8>
The Little Couple
`` ' The Little Couple ' Season 6 to Premiere Tuesday , March 4 on TLC '' . TV by the Numbers ( Press release ) . Retrieved February 5 , 2014 . Jump up ^ ``
Tuesday 's Cable Ratings : 10 - 19 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 10 - 26 - 10 '' . The Futon Critic . Jump up ^ ``
Tuesday 's Cable Ratings : 11 - 2 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 9 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday
's Cable Ratings : 11 - 23 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 30 - 10 '' . The Futon Critic . ^ Jump up to : `` Tuesday
's Cable Ratings : 5 - 31 - 11 '' . The Futon Critic .
</item 8>

<item 9>
The Little Couple
12 138 `` A Little Q&A '' June 30 , 2015 ( 2015 - 06 - 30 ) 1.44 Jen and Bill answer questions from their fans about their lives and feelings . Season 8 ( 2016
) ( edit ) No. in season No. in series Title Original air date U.S. viewers ( million ) 127 `` Zoey 's 4th Birthday '' January 5 , 2016 ( 2016 - 01 - 05 ) 2.61
In the Season 10 premiere , Zoey 's about to turn 4 , and Jen decides on a princess tea party theme for her celebration , but Bill worries that her planning is
a bit over the top . 128 `` Back to School '' January 12 , 2016 ( 2016 - 01 - 12 ) 2.09 The kids get haircuts as the new school year approaches . Also : Bill
takes Will grocery shopping for his lunches ; and Jen and Zoey go for a mani - pedi . 129 `` Safety First ! ''
</item 9>

<item 10>
Season 9 of *The Little Couple* featured two episodes: “New Challenges” (March 1, 2016), in which Jen and Bill visit an escape room, Zoey takes her first Indian
dance lesson, and the family attends Houston’s Chinese lantern festival; and “A Little 4-1-1” (March 8), where Jen and Bill answer questions about parenting,
life as little people, and their TV show. The listing also includes several references.
</item 10>

<item 11>
Season 6 of *The Little Couple* follows Jen and Bill through four episodes airing June 14–July 5, 2011: Jen prepares a keynote speech for a simulation
conference; they travel to Los Angeles for a procedure that becomes a prolonged wait; they anxiously await Jen’s eggs growing large enough for extraction; and
Jen’s parents move to Houston while searching for a place to stay.
</item 11>

<item 12>
*The Little Couple* follows neonatologist Jennifer Arnold and businessman Bill Klein. After early seasons beginning in 2009, the show documented their move into
a custom-built home and launch of a business. In 2013, they adopted Will from China and Zoey from India; both children have dwarfism. The series also showed
Arnold’s treatment for stage 4 choriocarcinoma, diagnosed after a nonviable pregnancy. Season 6, premiering in 2014,
</item 12>

<item 13>
The Little Couple
18 50 `` Pushing the House Forward '' November 30 , 2010 ( 2010 - 11 - 30 ) 1.59 Jen is needed on a case at the hospital leaving Bill to communicate her visions
for the look of the house . 19 51 `` This Changes Everything '' December 7 , 2010 ( 2010 - 12 - 07 ) N / A A big week for the couple ; Bill 's parents are in
town , and a big conversation with Dr. Boostanfar is on the horizon . The couple learn that Jen 's hormone shots are not doing as well as they first expected .
Season 4 ( 2011 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 52 `` Third Time 's a Charm ? '' May 31 , 2011 ( 2011 -
05 - 31 ) 1.19 The discovery of two fertile eggs leave Bill and Jen to wonder if there will be a reason to celebrate .
</item 13>

<item 14>
The Little Couple
22 73 `` The Start of Something Big '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.12 Bill and Jen ' must decide if they are willing to have their two embryos go
through genetic testing . 23 74 `` A Little More Q & A '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.14 Bill and Jen take viewer questions and an inside view of the
past four seasons . 24 75 `` Are We Pregnant ? '' November 1 , 2011 ( 2011 - 11 - 01 ) 1.50 Bill and Jen 's embryos have thawed and now it 's time to transfer
them to their surrogate . Season 5 ( 2012 -- 13 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 76 `` Getting Back on
Track '' March 20 , 2012 ( 2012 - 03 - 20 ) 1.11 Bill and Jen are ready to move forward following their surrogate 's miscarriage .
</item 14>

<item 15>
The Little Couple
9 135 `` New Challenges '' March 1 , 2016 ( 2016 - 03 - 01 ) N / A Jen and Bill have a night out just for adults at a local escape room . Meanwhile , Zoey has
her first Indian dance lesson ; and the family attends a Chinese lantern festival in Houston . 10 136 `` A Little 4 - 1 - 1 '' March 8 , 2016 ( 2016 - 03 - 08 )
N / A Bill and Jen answer questions and go over topics like parenting , issues from being little people , and having their own television show . References (
edit ) Jump up ^ `` TLC Heats Up Summer Schedule with New Premieres '' . The Futon Critic. April 27 , 2009 . Retrieved April 19 , 2013 . Jump up ^ Srikameswaran
, Anita ( August 7 , 2001 ) . `` Meet Dr. Arnold '' . Post-Gazette . Retrieved August 6 , 2013 . Jump up ^ George , Cindy ( May 24 , 2009 ) .
</item 15>

<item 16>
TLC renewed *The Little Couple* for a third season. References mention the show’s official Facebook page and Rocky and Maggie’s pet shop, which opened in
Houston’s Rice Village in February 2012. The series returned for season five on March 20, 2012.
</item 16>

<item 17>
*The Little Couple* is an American TLC reality series that premiered May 26, 2009. It follows businessman Bill Klein and neonatologist Dr. Jennifer Arnold, both
of whom have skeletal dysplasia, and their family, including children William and Zoey. The series lists eight seasons and 134 episodes, produced by LMNO
Productions; episodes run approximately 22–24 minutes.
</item 17>

<item 18>
The new season of *The Little Couple* premiered September 19, 2017. The couple made numerous TV appearances from 2009 through March 2012, including *The Oprah
Winfrey Show*, *The Today Show*, *The Dr. Oz Show*, *Good Day L.A.*, *The Wendy Williams Show*, ABC News, *Great Day Houston*, *The Doctors*, *Extreme Makeover:
Home Edition*, *Fox News*, and *Anderson*. The list ends mid-entry.
</item 18>

<item 19>
Episodes 53–56 of *The Little Couple* aired from May 31 to June 14, 2011. Bill and Jen spoke in Atlanta about adapting life for people with special needs; Jen
and her parents visited the Houston Rodeo; Bill checked out a pool while Jen was on call; and Bill surprised Jen with a horse-shaped birthday cake while her
mother was visiting.
</item 19>

<item 20>
The Little Couple
in season No. in series Title Original air date U.S. viewers ( millions ) 111 `` Zoey Makes 4 '' March 4 , 2014 ( 2014 - 03 - 04 ) 3.89 Jen and Bill go on a
trip to India to pick up their adopted daughter , Zoey , but they wonder how Will will react upon meeting his new baby sister . 112 `` The Unexpected '' March
11 , 2014 ( 2014 - 03 - 11 ) 3.16 Jen begins to feel ill on the way to New Delhi while she and Bill are in India to pick up their daughter , Zoey . She must
make a difficult decision in which she has to leave New Delhi and return to the U.S , affecting the whole family . 113 `` We 're in This Together '' March 18 ,
2014 ( 2014 - 03 - 18 ) 3.21 Jen finds out she has cancer and must go through treatment . Afterwards , the family decorates for Christmas .
</item 20>
=== END ITEM id=cf02d836e3136f73 ===

=== ITEM id=894f64e90666d1ba ===
Gold sentences and facts:
Sentence 0: Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.
  Fact 0.0: Yucca is a genus of perennial shrubs and trees.
  Fact 0.1: Yucca is in the family Asparagaceae.
  Fact 0.2: Yucca is in the subfamily Agavoideae.
Sentence 1: Rodgersia is a genus of flowering plants in the Saxifragaceae family.
  Fact 1.0: Rodgersia is a genus of flowering plants.
  Fact 1.1: Rodgersia is in the Saxifragaceae family.
Sentence 2:  "Rodgersia" are herbaceous perennials originating from east Asia.
  Fact 2.0: Rodgersia are herbaceous perennials.
  Fact 2.1: Rodgersia originate from east Asia.

Retrieved items:
<item 1>
Yucca glauca
Yucca glauca (syn.

 "Yucca angustifolia") is a species of perennial evergreen plant, adapted to xeric (dry)growth conditions.

 It is also known as small soapweed, soapweed yucca, Spanish bayonet, Great Plains yucca and beargrass.
</item 1>

<item 2>
The entries describe two Mexican semi-desert succulents, Echeveria setosa and E. elegans, and the genus Yucca: 40–50 arid-American and Caribbean shrubs and
trees with tough, sword-shaped leaves and flower panicles. Featured yuccas range from coastal U.S. and Caribbean habitats (Y. aloifolia) to California and Baja
(Hesperoyucca whipplei), Texas and northeastern Mexico (Y. rupic
</item 2>

<item 3>
Rodgersia
Rodgersia is a genus of flowering plants in the Saxifragaceae family.

 "Rodgersia" are herbaceous perennials originating from east Asia.
</item 3>

<item 4>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 4>

<item 5>
Yucca aloifolia
Yucca aloifolia is the type species for the genus Yucca.

 Common names include aloe yucca, dagger plant, and Spanish bayonet.

 It grows in sandy soils, especially on sand dunes along the coast.

 "Yucca aloifolia" is native to the Atlantic and Gulf Coasts of the United States from southern Virginia south to Florida and west to the Texas Gulf Coast, to
Mexico along the Yucatán coast, and to Bermuda, and parts of the Caribbean.

 Normally Yucca aloifolia is grown in USDA zones 8 through 11.

 Yucca aloifolia is a popular landscape plant in beach areas along the lower East Coast from Virginia to Florida.
</item 5>

<item 6>
Yucca brevifolia
Yucca brevifolia is a plant species belonging to the genus "Yucca".

 It is tree-like in habit, which is reflected in its common names: Joshua tree, yucca palm, tree yucca, and palm tree yucca.
</item 6>

<item 7>
Hesperoyucca whipplei
Hesperoyucca whipplei (syn.

 "Yucca whipplei" ) (chaparral yucca, our Lord's candle, Spanish bayonet, Quixote yucca or foothill yucca is a species of flowering plant closely related to,
and formerly usually included in, the genus "Yucca".

 It is native to southern California, United States and Baja California, Mexico, where it occurs mainly in chaparral, coastal sage scrub, and oak woodland plant
communities at altitudes of 0–2500 m.
</item 7>

<item 8>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 8>

<item 9>
Zygotritonia
Zygotritonia is a genus of herbaceous, perennial and bulbous plants in the Iris family (Iridaceae).

 It contains four species distributed in Tropical Africa.

 The genus name is derived from the word zygomorphic (meaning bilabiate), and the apparent resemblance to some species in the genus "Tritonia".
</item 9>

<item 10>
Yucca gloriosa var. tristis
Yucca gloriosa" var.

 "tristis (syn.

 Yucca recurvifolia, "Yucca gloriosa" var.

 "recurvifolia"), known as curve-leaf yucca, curved-leaved Spanish-dagger or pendulous yucca, is a variety of "Yucca gloriosa".

 It is often grown as an ornamental plant, but is native to the southeastern United States.

 In contrast to "Y. gloriosa" var.

 "tristis", the leaves of "Y. gloriosa" var.

 "gloriosa" are hard stiff, erect and narrower.
</item 10>

<item 11>
Yucca
Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.

 Its 40-50 species are notable for their rosettes of evergreen, tough, sword-shaped leaves and large terminal panicles of white or whitish flowers.

 They are native to the hot and dry (arid) parts of the Americas and the Caribbean.

 Early reports of the species were confused with the cassava ("Manihot esculenta").

 Consequently, Linnaeus mistakenly derived the generic name from the Taíno word for the latter, "yuca" (spelled with a single "c").

 It is commonly found growing in rural graveyards and when in bloom the cluster of (usually pale) flowers on a thin stalk appear as floating apparitions.
</item 11>

<item 12>
Eriogonum heracleoides
Eriogonum heracleoides (common names parsnipflower buckwheat, whorled buckwheat, and Wyeth buckwheat) has many flowering clusters that are cream or off-white in
color.

 Its usual habitat is rocky areas such as sagebrush deserts and Ponderosa pine forests.

 Parsnipflower buckwheat is in the genus "Eriogonum" and the family Polygonaceae which is a family of plants known as the "knotweed family".

 It inhabits much of the western part of the United States.
</item 12>

<item 13>
Yucca × schottii
Yucca" × "schottii is a plant species in the genus "Yucca", native to southern Arizona, southwestern New Mexico, and the northern parts of Sonora and Chihuahua.

.

 The common names are Schott's yucca, hoary yucca, and mountain yucca.

 The "×" in the name indicates that this is a nothospecies, regarded as being a natural hybrid between two other species.

 In this case, "Yucca" × "schottii" is believed to have originated as a hybrid between "Y. baccata" and "Y. madrensis".

 "Yucca" × "schottii" is firmly established and does reproduce freely in the wild.
</item 13>

<item 14>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 14>

<item 15>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 15>

<item 16>
Yucca rupicola
Yucca rupicola is a plant in the family Asparagaceae, known as the twistleaf yucca, twisted-leaf yucca, Texas yucca or twisted-leaf Spanish-dagger.

 The species was described by George Heinrich Adolf Scheele in 1850.

 This is a small, acaulescent plant with distinctive twisted leaves.

 It is native to the Edwards Plateau region of Texas and also to northeastern Mexico (Coahuila, Nuevo León).
</item 16>

<item 17>
Yucca jaliscensis
Yucca jaliscensis is a "Yucca" species native to the highlands of southwestern Mexico.

 Common names for this species include Jalisco Yucca, Jalisco Soapwort, Izote Yucca.

 It is native to mountainous areas at about 5000 feet in the States of Jalisco, Colima and Guanajuato.
</item 17>

<item 18>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 18>

<item 19>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 19>

<item 20>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 20>
=== END ITEM id=894f64e90666d1ba ===

=== ITEM id=e20aa6f0ff0e8657 ===
Gold sentences and facts:
Sentence 0:  He was awarded the 2012 Nobel Prize in Physics, jointly with Serge Haroche, for "ground-breaking experimental methods that enable measuring and manipulation of individual quantum systems."
  Fact 0.0: The recipient was awarded the 2012 Nobel Prize in Physics.
  Fact 0.1: The recipient shared the 2012 Nobel Prize in Physics jointly with Serge Haroche.
  Fact 0.2: The 2012 Nobel Prize in Physics was awarded for ground-breaking experimental methods that enable measuring and manipulation of individual quantum systems.
Sentence 1:  Since 2001, Haroche is a Professor at the Collège de France and holds the Chair of Quantum Physics.
  Fact 1.0: Since 2001, Serge Haroche has been a Professor at the Collège de France.
  Fact 1.1: Since 2001, Serge Haroche has held the Chair of Quantum Physics.

Retrieved items:
<item 1>
List of Nobel laureates in Physiology or Medicine
Each recipient receives a medal, a diploma and a monetary award that has varied throughout the years.

 In 1901, von Behring received 150,782 SEK, which is equal to 7,731,004 SEK in December 2008.

 In 2013, the prize was awarded to James E. Rothman, Randy W. Schekman and Thomas C. Südhof; they were recognised "after discovering how cells precisely
transport material".

 The award is presented in Stockholm at an annual ceremony on December 10, the anniversary of Nobel's death.
</item 1>

<item 2>
Ekhard Salje: Cambridge mineralogist and former Earth Sciences head. Peter Doherty: Australian veterinary immunologist; 1995 Lasker, 1996 medicine Nobel with
Zinkernagel, 1997 Australian of the Year. Antje Boetius: German geomicrobiologist; 2009 Leibniz laureate, studies seabed methane-oxidizing microbes and climate.
Brian Josephson: Welsh physicist; 1973 physics Nobel for the Joseph
</item 2>

<item 3>
David H. Bailey
David Harold Bailey (born 1948) is a mathematician and computer scientist.

 He received his B.S. in mathematics from Brigham Young University in 1972 and his Ph.D. in mathematics from Stanford University in 1976.

 He worked for 14 years as a computer scientist at NASA Ames Research Center, but since 1998 has been at the Lawrence Berkeley National Laboratory.

 He is now officially retired, but continues as an active researcher.

 He is also a Research Associate at the University of California, Davis, Department of Computer Science.
</item 3>

<item 4>
Serge Haroche
Serge Haroche (born 11 September 1944) is a French physicist who was awarded the 2012 Nobel Prize for Physics jointly with David J. Wineland for
"ground-breaking experimental methods that enable measuring and manipulation of individual quantum systems", a study of the particle of light, the photon.

 This and his other works developed laser spectroscopy.

 Since 2001, Haroche is a Professor at the Collège de France and holds the Chair of Quantum Physics.

 In 1971 he defended his doctoral thesis in physics at the University of Paris VI, his research has been conducted under the direction of Claude
Cohen-Tannoudji.
</item 4>

<item 5>
List of female Nobel laureates
The Nobel Prizes are awarded annually by the Royal Swedish Academy of Sciences, the Swedish Academy, the Karolinska Institute, and the Norwegian Nobel Committee
to individuals who make outstanding contributions in the fields of Chemistry, Physics, Literature, Peace, Physiology or Medicine and Economics.

 All but the economics prize were established by the 1895 will of Alfred Nobel, which dictates that the awards should be administered by the Nobel Foundation.

 The Nobel prize in Economics, or The Sveriges Riksbank Prize in Economic Sciences in Memory of Alfred Nobel, was established in 1968 by the Sveriges Riksbank,
the central bank of Sweden, for outstanding contributions in the field of Economics.

 Each prize is awarded by a separate committee; the Royal Swedish Academy of Sciences awards the Prizes in Physics, Chemistry, and Economics, the Swedish
Academy awards the Prize in Literature, the Karolinska Institute awards the Prize in Physiology or Medicine, and the Norwegian Nobel Committee awards the Prize
in Peace.

 Each recipient receives a medal, a diploma and a cash prize that has varied throughout the years.
</item 5>

<item 6>
List of Nobel laureates in Chemistry
The Nobel Prize in Chemistry (Swedish: "Nobelpriset i kemi" ) is awarded annually by the Royal Swedish Academy of Sciences to scientists in the various fields
of chemistry.

 It is one of the five Nobel Prizes established by the 1895 will of Alfred Nobel, who died in 1896.

 These prizes are awarded for outstanding contributions in chemistry, physics, literature, peace, and physiology or medicine.

 As dictated by Nobel's will, the award is administered by the Nobel Foundation and awarded by a committee that consists of five members elected by the Royal
Swedish Academy of Sciences.

 The first Nobel Prize in Chemistry was awarded in 1901 to Jacobus Henricus van 't Hoff, of the Netherlands.

 Each recipient receives a medal, a diploma and a monetary award prize that has varied throughout the years.

 In 1901, van 't Hoff received 150,782 SEK, which is equal to 7,731,004 SEK in December 2007.

 The award is presented in Stockholm at an annual ceremony on December 10, the anniversary of Nobel's death.
</item 6>

<item 7>
The entries profile Danish popular-science author Tor Nørretranders, who introduced “exformation,” and British science journalist David Bradley. They describe
popular science, the Thomas Merton justice award, Swedish scholar and feminist Ebba Witt-Brattström, children’s series Barna Hedenhös, the Camanachd Cup’s
Albert Smith Medal, illustrator Jenny Nyström, and the historic French journal *Annales de chimie et de physique*. The remaining entries outline Nobel
</item 7>

<item 8>
William McGinnis
William "Bill" McGinnis, Ph.D. is a molecular biologist and professor of biology at the University of California San Diego.

 At UC San Diego he has also served as the Chairman of the Department of Biology from July 1998 - June 1999, as Associate Dean of the Division of Natural
Sciences from July 1, 1999 - June 2000, and as Interim Dean of the newly established Division of Biological Sciences from July 1, 2000 - February 1, 2001.

 Dr. McGinnis was appointed Dean of the Divisional Biological Sciences on July 1, 2013
</item 8>

<item 9>
Nicolai V. Krylov
Bellman equations), which were examined with stochastic methods.

 This led to the Evans-Krylov theory, for which he received with Lawrence C. Evans in 2004 the Leroy P. Steele Prize of the American Mathematical Society (for
work done simultaneously and independently by both Krylov and Evans).

 They proved the second order differentiability (Hölder continuity of the second derivative) of the solutions of convex, completely nonlinear, second order
elliptical partial differential equations and thus the existence of "classical solutions" (Theorem of Evans-Krylov).

 He was in 1978 at Helsinki and in 1986 at Berkeley an Invited Speaker for the ICM.

 He received the Humboldt Research Award in 2001.

 In 1993 he was elected a member of the American Academy of Arts and Sciences (1993).

 He should not be confused with the mathematician Nikolay M. Krylov.
</item 9>

<item 10>
James A. Winnefeld Jr.
James Alexander "Sandy" Winnefeld Jr. (born April 24, 1956) is a retired(On Special Mission in Afghanistan).

 United States Navy admiral who served as the ninth Vice Chairman of the Joint Chiefs of Staff from August 4, 2011 to July 31, 2015.

 He previously served as the fourth Commander, U.S. Northern Command (USNORTHCOM) and the 21st Commander, North American Aerospace Defense Command (NORAD) from
May 19, 2010 to August 3, 2011.

 Prior to that, Winnefeld served as Director for Strategic Plans and Policy, The Joint Staff which he concurrently served as the Senior Member, U.S. Delegation
to the U.N. Military Staff Committee.

 His other operational commands include serving as the Commander, U.S. Sixth Fleet and Commander, Allied Joint Command Lisbon.

 As the Vice Chairman of the Joint Chiefs of Staff, Winnefeld was the second highest-ranking officer in the United States Armed Forces, second only to the
Chairman of the Joint Chiefs of Staff.

 In 2015, he retired from the Navy after over 37 years of service.
</item 10>

<item 11>
Nobel Prize in Physics
The Nobel Prize in Physics (Swedish: "Nobelpriset i fysik" ) is a yearly award given by the Royal Swedish Academy of Sciences for those who conferred the most
outstanding contributions for mankind in the field of physics.

 It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895 and awarded since 1901; the others being the Nobel Prize in Chemistry, Nobel
Prize in Literature, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 11>

<item 12>
List of Nobel laureates in Physiology or Medicine
The Nobel Prize in Physiology or Medicine (Swedish: "Nobelpriset i fysiologi eller medicin" ) is awarded annually by the Swedish Karolinska Institute to
scientists and doctors in the various fields of physiology or medicine.

 It is one of the five Nobel Prizes established by the 1895 will of Alfred Nobel (who died in 1896), awarded for outstanding contributions in chemistry,
physics, literature, peace, and physiology or medicine.

 As dictated by Nobel's will, the award is administered by the Nobel Foundation and awarded by a committee that consists of five members and an executive
secretary elected by the Karolinska Institute.

 While commonly referred to as the Nobel Prize in Medicine, Nobel specifically stated that the prize be awarded for "physiology or medicine" in his will.

 Because of this, the prize can be awarded in a broader range of fields.

 The first Nobel Prize in Physiology or Medicine was awarded in 1901 to Emil Adolf von Behring, of Germany.

 Each recipient receives a medal, a diploma and a monetary award that has varied throughout the years.
</item 12>

<item 13>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 13>

<item 14>
François Englert
François Baron Englert (] ; born 6 November 1932) is a Belgian theoretical physicist and 2013 Nobel prize laureate (shared with Peter Higgs).

 He is Professor emeritus at the Université libre de Bruxelles (ULB) where he is member of the Service de Physique Théorique.

 He is also a Sackler Professor by Special Appointment in the School of Physics and Astronomy at Tel Aviv University and a member of the Institute for Quantum
Studies at Chapman University in California.

 He was awarded the 2010 J. J. Sakurai Prize for Theoretical Particle Physics (with Gerry Guralnik, C. R. Hagen, Tom Kibble, Peter Higgs, and Robert Brout), the
Wolf Prize in Physics in 2004 (with Brout and Higgs) and the High Energy and Particle Prize of the European Physical Society (with Brout and Higgs) in 1997 for
the mechanism which unifies short and long range interactions by generating massive gauge vector bosons.

 He has made contributions in statistical physics, quantum field theory, cosmology, string theory and supergravity.
</item 14>

<item 15>
David Hildebrand Wilson
David Hildebrand Wilson is the co-founder, along with his wife, Diana Wilson, of the enigmatic Museum of Jurassic Technology in Los Angeles, California.

 After high school, Wilson enrolled at Kalamazoo College where he majored in urban entomology with a minor in art.

 He received an MFA in Experimental Animation from the California Institute of the Arts in 1976.

 He was awarded the MacArthur Fellowship and the Creative Capital Moving Image Award in 2001.

 He and his museum are the subject of the book, "Mr. Wilson's Cabinet of Wonder", published in 1995.
</item 15>

<item 16>
Umesh Varshney
Umesh Varshney (born 1957) is an Indian molecular biologist, academician and the head of the "Prof.Umesh Varshney's Lab" at the Indian Institute of Science,
Bengaluru.

 He is a J. C. Bose National Fellow of the Department of Science and Technology and is known for his studies on protein synthesis and DNA repair in "Escherichia
coli" and Mycobacterium tuberculosis.

 An elected fellow of the Indian Academy of Sciences, Indian National Science Academy and the National Academy of Sciences (India), he is also a recipient of
the National Bioscience Award for Career Development of the Government of India.

 The Council of Scientific and Industrial Research, the apex agency of the Government of India for scientific research, awarded him the Shanti Swarup Bhatnagar
Prize for Science and Technology, one of the highest Indian science awards, in 2001, and then in 2014 with the G. N. Ramachandran Gold Medal for Excellence in
Biological Sciences & Technology for his contributions to biological sciences.
</item 16>

<item 17>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 17>

<item 18>
François Englert
He is the recipient of the 2013 Prince of Asturias Award in technical and scientific research, together with Peter Higgs and the CERN.
</item 18>

<item 19>
Brian Josephson
Brian David Josephson, {'1': ", '2': ", '3': ", '4': "} (born 4 January 1940), is a Welsh theoretical physicist and professor emeritus of physics at the
University of Cambridge.

 Best known for his pioneering work on superconductivity and quantum tunnelling, he was awarded the Nobel Prize in Physics in 1973 for his prediction of the
Josephson effect, made in 1962 when he was a 22-year-old PhD student at Cambridge University.

 Josephson is the only Welshman to have won a Nobel Prize in Physics.

 He shared the prize with physicists Leo Esaki and Ivar Giaever, who jointly received half the award for their own work on quantum tunnelling.
</item 19>

<item 20>
David J. Wineland
David Jeffrey Wineland (born February 24, 1944) is an American Nobel-laureate physicist at the National Institute of Standards and Technology (NIST) physics
laboratory.

 His work has included advances in optics, specifically laser cooling trapped ions and using ions for quantum computing operations.

 He was awarded the 2012 Nobel Prize in Physics, jointly with Serge Haroche, for "ground-breaking experimental methods that enable measuring and manipulation of
individual quantum systems."
</item 20>
=== END ITEM id=e20aa6f0ff0e8657 ===
