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

=== ITEM id=1acf796976cd4c26 ===
Gold sentences and facts:
Sentence 0: A primary ossification center is the first area of a bone to start ossifying . It usually appears during prenatal development in the central part of each developing bone . In long bones the primary centers occur in the diaphysis / shaft and in irregular bones the primary centers occur usually in the body of the bone . Most bones have only one primary center ( e.g. all long bones ) but some irregular bones such as the os coxa ( hip ) and vertebrae have multiple primary centers .
  Fact 0.0: A primary ossification center is the first area of a bone to start ossifying.
  Fact 0.1: A primary ossification center usually appears during prenatal development.
  Fact 0.2: A primary ossification center usually appears in the central part of each developing bone.
  Fact 0.3: In long bones, the primary centers occur in the diaphysis (shaft).
  Fact 0.4: In irregular bones, the primary centers usually occur in the body of the bone.
  Fact 0.5: Most bones have only one primary center, such as all long bones.
  Fact 0.6: Some irregular bones have multiple primary centers.
  Fact 0.7: The os coxa (hip) is an irregular bone with multiple primary centers.
  Fact 0.8: Vertebrae have multiple primary centers.

Retrieved items:
<item 1>
Ossification center
Anatomy , descriptive and applied . the University of California : Lea & Febiger . Development of bone Ossification Triradiate cartilage Limb development Limb
bud Apical ectodermal ridge Zone of polarizing activity Sclerotome Myotome Septum transversum Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Ossification_center&oldid=808049222 '' Categories : Wikipedia articles incorporating text from the 20th edition of
Gray 's Anatomy ( 1918 ) Skeletal system Tissues ( biology ) Hidden categories : Articles needing additional references from May 2011 All articles needing
additional references Medicine infobox template using GraySubject or GrayPage Medicine infobox template using Dorlands parameter Talk About Wikipedia Nederlands
Edit links This page was last edited on 31 October 2017 , at 15 : 42 . About Wikipedia
</item 1>

<item 2>
Human fertilization
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 2>

<item 3>
Human fertilization
1 Cortical reaction 2 Fusion 2.1 Cell membranes 2.2 Transformations 2.3 Replication 2.4 Mitosis 3 Fertilization age 4 Diseases 5 See also 6 References 7
External links Anatomy ( edit ) Corona radiata ( edit ) The sperm binds through the corona radiata , a layer of follicle cells on the outside of the secondary
oocyte . Fertilization occurs when the nucleus of both a sperm and an egg fuse to form a diploid cell , known as zygote . The successful fusion of gametes forms
a new organism . Cone of attraction and perivitelline membrane ( edit ) Where the spermatozoon is about to pierce , the yolk ( ooplasm ) is drawn out into a
conical elevation , termed the cone of attraction or reception cone . Once the spermatozoon has entered , the peripheral portion of the yolk changes into a
membrane , the perivitelline membrane , which prevents the passage of additional spermatozoa .
</item 3>

<item 4>
Middle cranial fossa
p. 154 . ISBN 9781437735802 . Additional images ( edit ) Middle cranial fossa at human foetus Base of skull Middle cranial fossa Middle cranial fossa Middle
cranial fossa External links ( edit ) Wikimedia Commons has media related to Middle cranial fossa . Anatomy photo : 22 : os - 0802 at the SUNY Downstate Medical
Center Compound structures of skull Neurocranium Calvaria Diploë Asterion Pterion Stephanion Inion Bregma Lambda Fossae anterior middle posterior cranial cavity
Base of skull Fontanelle anterior posterior sphenoidal mastoid Facial skeleton Nasion Gonion Both dacryon zygomatic arch temporal fossa infratemporal fossa
pterygomaxillary fissure pterygopalatine fossa Foramina of the skull ( and canals , fissures , meatus , and hiatus ) Anterior cranial fossa to Orbit : ethmoidal
foramina anterior posterior to Nasal cavity : olfactory foramina ( CN - I ) foramen cecum Middle cranial fossa to Orbit : optic canal ( CN - II ) superior
orbital fissure ( CN - III ,
</item 4>

<item 5>
Middle cranial fossa
Lateral to the foramen ovale is the foramen spinosum , for the passage of the middle meningeal vessels , and a recurrent branch from the mandibular nerve .
Medial to the foramen ovale is the foramen lacerum ; in the fresh state the lower part of this aperture is filled up by a layer of fibrocartilage , while its
upper and inner parts transmit the internal carotid artery surrounded by a plexus of sympathetic nerves . The nerve of the pterygoid canal and a meningeal
branch from the ascending pharyngeal artery pierce the layer of fibrocartilage .
</item 5>

<item 6>
Gallbladder
Early in development , the human embryo has three germ layers and abuts an embryonic yolk sac . During the second week of embryogenesis , as the embryo grows ,
it begins to surround and envelop portions of this sac . The enveloped portions form the basis for the adult gastrointestinal tract . Sections of this foregut
begin to differentiate into the organs of the gastrointestinal tract , such as the esophagus , stomach , and intestines . During the fourth week of
embryological development , the stomach rotates . The stomach , originally lying in the midline of the embryo , rotates so that its body is on the left . This
rotation also affects the part of the gastrointestinal tube immediately below the stomach , which will go on to become the duodenum . By the end of the fourth
week , the developing duodenum begins to spout a small outpouching on its right side , the hepatic diverticulum , which will go on to become the biliary tree .
Just below this is a second outpouching , known as the cystic diverticulum , that will eventually develop into the gallbladder . Function ( edit ) 1 .
</item 6>

<item 7>
Brain
Most of the enlargement of the primate brain comes from a massive expansion of the cerebral cortex , especially the prefrontal cortex and the parts of the
cortex involved in vision . The visual processing network of primates includes at least 30 distinguishable brain areas , with a complex web of interconnections
. It has been estimated that visual processing areas occupy more than half of the total surface of the primate neocortex . The prefrontal cortex carries out
functions that include planning , working memory , motivation , attention , and executive control . It takes up a much larger proportion of the brain for
primates than for other species , and an especially large fraction of the human brain . Development Main article : Neural development Brain of a human embryo in
the sixth week of development . The brain develops in an intricately orchestrated sequence of stages . It changes in shape from a simple swelling at the front
of the nerve cord in the earliest embryonic stages , to a complex array of areas and connections . Neurons are created in special zones that contain stem cells
, and then migrate through the tissue to reach their ultimate locations .
</item 7>

<item 8>
Retina
The role of Pax6 in eye development was elegantly demonstrated by Walter Gehring and colleagues , who showed that ectopic expression of Pax6 can lead to eye
formation on Drosophila antennae , wings , and legs . The optic vesicle gives rise to three structures : the neural retina , the retinal pigmented epithelium ,
and the optic stalk . The neural retina contains the retinal progenitor cells ( RPCs ) that give rise to the seven cell types of the retina . Differentiation
begins with the retinal ganglion cells and concludes with production of the Muller glia . Although each cell type differentiates from the RPCs in a sequential
order , there is considerable overlap in the timing of when individual cell types differentiate . The cues that determine a RPC daughter cell fate are coded by
multiple transcription factor families including the bHLH and homeodomain factors . In addition to guiding cell fate determination , cues exist in the retina to
determine the dorsal - ventral ( D-V ) and nasal - temporal ( N-T ) axes .
</item 8>

<item 9>
Human fertilization
doi : 10.1016 / j. jpeds. 2004.07. 010 . External links ( edit ) Fertilization ( Conception ) ( hide ) Human physiology of sexual reproduction Menstrual cycle
Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium
oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination
Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation
( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset
hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary --
gonadal axis Hypothalamic
</item 9>

<item 10>
Ossification center
Here and there the matrix between two cells of the same row also becomes calcified , and transverse bars of calcified substance stretch across from one
calcareous column to another . Thus there are longitudinal groups of the cartilage cells enclosed in oblong cavities , the walls of which are formed of
calcified matrix which cuts off all nutrition from the cells ; the cells , in consequence , atrophy , leaving spaces called the primary areolæ . Types of
ossification centers ( edit ) Section of fetal bone of cat . ir . Irruption of the subperiosteal tissue . p . Fibrous layer of the periosteum . o . Layer of
osteoblasts . im . Subperiosteal bony deposit . There are two types of ossification centers -- primary and secondary . A primary ossification center is the
first area of a bone to start ossifying . It usually appears during prenatal development in the central part of each developing bone . In long bones the primary
centers occur in the diaphysis / shaft and in irregular bones the primary centers occur usually in the body of the bone .
</item 10>

<item 11>
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 11>

<item 12>
Brain
For example , primates have brains 5 to 10 times larger than the formula predicts . Predators tend to have larger brains than their prey , relative to body size
. The main subdivisions of the embryonic vertebrate brain , which later differentiate into the forebrain , midbrain and hindbrain . All vertebrate brains share
a common underlying form , which appears most clearly during early stages of embryonic development . In its earliest form , the brain appears as three swellings
at the front end of the neural tube ; these swellings eventually become the forebrain , midbrain , and hindbrain ( the prosencephalon , mesencephalon , and
rhombencephalon , respectively ) . At the earliest stages of brain development , the three areas are roughly equal in size . In many classes of vertebrates ,
such as fish and amphibians , the three parts remain similar in size in the adult , but in mammals the forebrain becomes much larger than the other parts , and
the midbrain becomes very small . The brains of vertebrates are made of very soft tissue . Living brain tissue is pinkish on the outside and mostly white on the
inside , with subtle variations in color .
</item 12>

<item 13>
Human fertilization
The process of fertilization involves a sperm fusing with an ovum . The most common sequence begins with ejaculation during copulation , follows with ovulation
, and finishes with fertilization . Various exceptions to this sequence are possible , including artificial insemination , in vitro fertilization , external
ejaculation without copulation , or copulation shortly after ovulation . Upon encountering the secondary oocyte , the acrosome of the sperm produces enzymes
which allow it to burrow through the outer jelly coat of the egg . The sperm plasma then fuses with the egg 's plasma membrane , the sperm head disconnects from
its flagellum and the egg travels down the Fallopian tube to reach the uterus . In vitro fertilization ( IVF ) is a process by which egg cells are fertilized by
sperm outside the womb , in vitro . Contents ( hide ) 1 Anatomy 1.1 Corona radiata 1.2 Cone of attraction and perivitelline membrane 1.3 Sperm preparation 1.4
Zona pellucida 1.4.
</item 13>

<item 14>
Ossification center
Most bones have only one primary center ( e.g. all long bones ) but some irregular bones such as the os coxa ( hip ) and vertebrae have multiple primary centers
. A secondary ossification center is the area of ossification that appears after the primary ossification center has already appeared -- most of which appear
during the postnatal and adolescent years . Most bones have more than one secondary ossification center . In long bones , the secondary centres appear in the
epiphyses . References ( edit ) This article incorporates text in the public domain from the 20th edition of Gray 's Anatomy ( 1918 ) Jump up ^ Gray and Spitzka
( 1910 ) , page 44 . Bibliography ( edit ) Gray , Henry ; Spitzka , Edward Anthony ( 1910 ) . Anatomy , descriptive and applied . the University of California :
Lea & Febiger .
</item 14>

<item 15>
Brain
Once neurons have positioned themselves , their axons sprout and navigate through the brain , branching and extending as they go , until the tips reach their
targets and form synaptic connections . In a number of parts of the nervous system , neurons and synapses are produced in excessive numbers during the early
stages , and then the unneeded ones are pruned away . For vertebrates , the early stages of neural development are similar across all species . As the embryo
transforms from a round blob of cells into a wormlike structure , a narrow strip of ectoderm running along the midline of the back is induced to become the
neural plate , the precursor of the nervous system . The neural plate folds inward to form the neural groove , and then the lips that line the groove merge to
enclose the neural tube , a hollow cord of cells with a fluid - filled ventricle at the center . At the front end , the ventricles and cord swell to form three
vesicles that are the precursors of the forebrain , midbrain , and hindbrain .
</item 15>

<item 16>
Middle cranial fossa
Middle cranial fossa - wikipedia Middle cranial fossa Jump to : navigation , search Middle cranial fossa Base of the skull . Upper surface . ( Middle cranial
fossa is the centermost of the three indentations , in pink and yellow . ) Details Identifiers Latin fossa cranii media TA A02. 1.00. 049 FMA 54369 Anatomical
terminology ( edit on Wikidata ) The middle cranial fossa , deeper than the anterior cranial fossa , is narrow medially and widens laterally to the sides of the
skull . It is separated from the posterior fossa by the clivus and the petrous crest . It is bounded in front by the posterior margins of the lesser wings of
the sphenoid bone , the anterior clinoid processes , and the ridge forming the anterior margin of the chiasmatic groove ; behind , by the superior angles of the
petrous portions of the temporal bones and the dorsum sellæ ; laterally by the temporal squamæ , sphenoidal angles of the parietals , and greater wings of the
sphenoid .
</item 16>

<item 17>
Brain
At the next stage , the forebrain splits into two vesicles called the telencephalon ( which will contain the cerebral cortex , basal ganglia , and related
structures ) and the diencephalon ( which will contain the thalamus and hypothalamus ) . At about the same time , the hindbrain splits into the metencephalon (
which will contain the cerebellum and pons ) and the myelencephalon ( which will contain the medulla oblongata ) . Each of these areas contains proliferative
zones where neurons and glial cells are generated ; the resulting cells then migrate , sometimes for long distances , to their final positions . Once a neuron
is in place , it extends dendrites and an axon into the area around it . Axons , because they commonly extend a great distance from the cell body and need to
reach specific targets , grow in a particularly complex way . The tip of a growing axon consists of a blob of protoplasm called a growth cone , studded with
chemical receptors .
</item 17>

<item 18>
Gamete
Retrieved 8 March 2015 . ( hide ) Human physiology of sexual reproduction Menstrual cycle Menarche Menstruation Follicular phase Ovulation Luteal phase
Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human
sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination Fertilisation / Fertility Implantation Pregnancy
Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation ( Feminization Virilization ) Puberty (
Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset hypogonadism ) Tanner scale Egg Ovum
Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary -- gonadal axis Hypothalamic -- pituitary --
prolactin axis Andrology Hormone Breast Thelarche Breast development Lactation Breastfeeding Retrieved from `` https://en.
</item 18>

<item 19>
Crown-of-thorns starfish
Life - cycle ( edit ) Gametes and embryos ( edit ) Stained cross-section of ripe ovary full of ova Stained cross-section of testis ( sperm are blue ) Spawning
First cell divisions within fertilised eggs , ca . 0.3 mm diam Free - living gastrula stage , ca . 0.5 mm long Gonads increase in size as the animals become
sexually mature and at maturity fill the arms and extend into the disk region . The ripe ovaries and testes are readily distinguished with the former being more
yellow and having larger lobes . In section they are very different with the ovaries densely filled with nutrient - packed ova ( see ovum and photograph ) and
the testes densely filled with sperm , which consist of little more than a nucleus and flagellum .
</item 19>

<item 20>
Ossification center
Ossification center - wikipedia Ossification center Jump to : navigation , search This article needs additional citations for verification . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2011 ) ( Learn how and when to remove this
template message ) Ossification center X-ray of ossification centers in a child . Details Identifiers Latin centrum ossificationis Dorlands / Elsevier 12227335
TA A02. 0.00. 043 FMA 75436 Anatomical terminology ( edit on Wikidata ) The first step in ossification of the cartilage is that the cartilage cells , at the
point where ossification is commencing and which is termed as an ossification center , enlarge and arrange themselves in rows . The matrix in which they are
imbedded increases in quantity , so that the cells become further separated from each other . A deposit of calcareous material now takes place in this matrix ,
between the rows of cells , so that they become separated from each other by longitudinal columns of calcified matrix , presenting a granular and opaque
appearance .
</item 20>
=== END ITEM id=1acf796976cd4c26 ===

=== ITEM id=916cfb7ec86aec84 ===
Gold sentences and facts:
Sentence 0: All I Want for Christmas Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan , New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency . The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included `` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . ''
  Fact 0.0: 'All I Want for Christmas Is You, a Night of Joy and Festivity' is the first concert residency by American singer Mariah Carey.
  Fact 0.1: The residency is performed annually at the Beacon Theatre in Manhattan, New York.
  Fact 0.2: The residency began on December 15, 2014.
  Fact 0.3: The residency will conclude on December 22, 2017.
  Fact 0.4: The residency completes six legs and thirty-four shows.
  Fact 0.5: Billboard revealed that the six dates had sold out with a total of 16,196 tickets.
  Fact 0.6: The six dates grossed $1.5 million during the first leg of the residency.
  Fact 0.7: The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You.
  Fact 0.8: The main set list for the show included additional non-holiday tracks.
  Fact 0.9: The show included a cast of forty.
  Fact 0.10: The show's cast included a gospel choir, a clutch of carolers, several acrobats, and a hyperactive round of kid singer/dancers.

Retrieved items:
<item 1>
All I Want for Christmas Is You, a Night of Joy and Festivity
196 / 16,196 ( 100 % ) $1,563,173 December 16 , 2014 December 18 , 2014 December 20 , 2014 December 21 , 2014 December 22 , 2014 Leg 2 -- North America December
8 , 2015 Beacon Theatre New York City United States N / A N / A N / A December 9 , 2015 December 11 , 2015 December 12 , 2015 December 14 , 2015 December 15 ,
2015 December 17 , 2015 December 18 , 2015 Leg 3 -- North America December 5 , 2016 Beacon Theatre New York City United States 7 / 9 23,392 / 24,169 ( 96 % )
$2,369,921 December 7 , 2016 December 8 , 2016 December 10 , 2016 December 11 , 2016 December 13 , 2016 December 14 , 2016 December 16 , 2016 December 17 ,
</item 1>

<item 2>
Can't Get You Out of My Head
Impossible Princess `` Too Far '' `` Cowboy Style '' `` Some Kind of Bliss '' `` Did It Again '' `` Breathe '' Light Years `` Spinning Around '' `` On a Night
Like This '' `` Your Disco Needs You '' `` Please Stay '' `` Butterfly '' `` Kids '' Fever `` Ca n't Get You Out of My Head '' `` In Your Eyes '' `` Love at
First Sight '' `` Come into My World '' Body Language `` Slow '' `` Red Blooded Woman '' `` Chocolate '' Ultimate Kylie `` I Believe in You '' `` Giving You Up
'' X `` 2 Hearts '' `` Wow '' `` In My Arms '' `` Speakerphone '' `` All I See '' `` The One '' Aphrodite `` All the Lovers '' `` Get Outta My Way '' `` Put
Your Hands Up ( If You Feel Love ) '' `` Aphrodite '' `` Better than Today '' A Kylie Christmas `` Let It Snow '' `` Santa Baby '' The Abbey Road Sessions ``
Flower '' Kiss Me Once `` Into the Blue '' `` I Was Gonna Cancel '' `` Sexercize '' `` Beautiful '' Kylie + Garibay `` Black and White '' Kylie Christmas `` It
's the Most Wonderful Time of the Year '' `` Santa Claus
</item 2>

<item 3>
All I Want for Christmas Is My Two Front Teeth
Drag performer and singer RuPaul parodied the song on his Christmas album Ho , Ho , Ho . In his version , the singer lists `` a litany of plastic surgery
requests '' that he would like to receive for the holiday . In 1986 , the song title was parodied in `` All I Want for Christmas Is a Dukla Prague Away Kit ''
by the band Half Man Half Biscuit on The Trumpton Riots EP . Country music parodist Cledus T. Judd parodied the song on his 2002 Christmas album Cledus Navidad
. Titled `` All I Want for Christmas Is Two Gold Front Teef '' , Judd 's parody is performed in rap . See also ( edit ) List of number - one singles of 1949 (
U.S. ) References ( edit ) Jump up ^ Ancestry.com . Social Security Death Index ( database on - line ) . Provo , UT , USA : The Generations Network , Inc. ,
2009 . ^ Jump up to : `` Donald Yetter Gardner , 91 , Songwriter '' . The New York Times .
</item 3>

<item 4>
All I Want for Christmas Is You, a Night of Joy and Festivity
eonline.com/news/896163/mariah-carey-further-postpones-christmas-tour-over-health-issues Book : Merry Christmas II You ( hide ) Mariah Carey Albums Songs Awards
and nominations Singles Videography Performances Studio albums Mariah Carey Emotions Music Box Merry Christmas Daydream Butterfly Rainbow Charmbracelet The
Emancipation of Mimi E = MC2 Memoirs of an Imperfect Angel Merry Christmas II You Me . I Am Mariah ...
</item 4>

<item 5>
All I Want for Christmas Is You, a Night of Joy and Festivity
The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included
`` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . '' Contents ( hide ) 1
Background and development 2 Critical reception 3 Commercial performance 4 Set list 5 Residency dates 5.1 Cancelled shows 6 References Background and
development ( edit ) Mariah Carey released her fourteenth studio album , titled Me . I Am Mariah ... The Elusive Chanteuse , on May 27 , 2014 . It debuted at
number three on the Billboard 200 album chart with opening week sales of 58,000 copies in the United States , and number one on the Top R&B / Hip - Hop Albums
chart . Carey embarked on her eighth concert tour called The Elusive Chanteuse Show in October and November later that year , whereby she performed concerts
throughout East Asia , South East Asia and Australasia .
</item 5>

<item 6>
All I Want for Christmas Is You, a Night of Joy and Festivity
Commercial performance ( edit ) Following the announcement of the residency in October 2014 , tickets for shows on December 15 , 16 , 18 and 20 went on pre-sale
on November 3 for Citigroup cardholders , while general release followed a week later on November 10 . Additional dates for December 21 and 22 were later
released . Billboard later announced that the six dates generated a 100 % attendance , with Carey playing to a total of 16,196 people and the shows grossing
$1,563,173 in total . In October 2015 , a new string of dates were announced once again at the Beacon Theatre with tickets available on October 17 via
Ticketmaster . Set list ( edit ) This set list is representative of the performance on December 18 , 2014 . It is not necessarily representative of all concerts
for the duration of the shows . `` Hark ! The Herald Angels Sing '' / `` Gloria ( In Excelsis Dio ) '' `` Charlie Brown Christmas '' `` Oh Santa ! ''
</item 6>

<item 7>
All I Want for Christmas Is You, a Night of Joy and Festivity
I Am Mariah ... The Elusive Chanteuse Live albums MTV Unplugged Compilation albums # 1 's Greatest Hits The Remixes The Ballads The Essential Mariah Carey # 1
to Infinity Soundtrack albums Glitter Video albums The First Vision MTV Unplugged + 3 Here Is Mariah Carey Fantasy : Mariah Carey at Madison Square Garden
Around the World # 1 's The Adventures of Mimi Television VH1 Divas American Idol A Christmas Melody Mariah 's World Concert tours Music Box Tour Daydream World
Tour Butterfly World Tour Rainbow World Tour Charmbracelet World Tour The Adventures of Mimi Angels Advocate Tour The Elusive Chanteuse Show The Sweet Sweet
Fantasy Tour All the Hits Tour The # 1 's Tour Concert residencies Live at the Pearl All I Want for Christmas Is You , a Night of Joy and Festivity # 1 to
Infinity Fragrances M by Mariah Carey Luscious Pink Forever Companies Monarc Entertainment Butterfly MC Records Related topics Tommy Mottola Nick Cannon Lionel
Cole James Packer VH1 Divas Book Portal Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
All I Want for Christmas Is You, a Night of Joy and Festivity
of shows 6 in 2014 8 in 2015 9 in 2016 11 in 2017 34 in total Attendance 65,195 ( 93 % ) Box office $7,335,589 Mariah Carey concert chronology The Elusive
Chanteuse Show ( 2014 ) All I Want for Christmas Is You , a Night of Joy & Festivity ( 2014 - 17 ) Number 1 to Infinity ( 2015 -- 17 ) All I Want for Christmas
Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan ,
New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard
revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency .
</item 8>

<item 9>
Can't Get You Out of My Head
and White '' Kylie Christmas `` It 's the Most Wonderful Time of the Year '' `` Santa Claus Is Comin ' to Town '' `` Winter Wonderland '' `` Christmas Wrapping
'' `` Only You '' `` Every Day 's Like Christmas '' `` I 'm Gonna Be Warm This Winter '' `` 2000 Miles '' `` Have Yourself a Merry Little Christmas '' `` 100
Degrees '' Kylie Christmas : Snow Queen Edition `` Stay Another Day '' `` At Christmas '' `` Wonderful Christmastime '' `` I Wish It Could Be Christmas Everyday
'' `` Christmas Lights '' `` Everybody 's Free ( To Feel Good ) '' `` Night Fever '' Golden `` Dancing '' `` Stop Me from Falling '' `` Raining Glitter '' ARIA
Award for Single of the Year `` You 're the Voice '' by John Farnham ( 1987 ) `` Beds Are Burning '' by Midnight Oil ( 1988 ) `` Under the Milky Way '' by The
Church ( 1989 ) `` Crying in the Chapel '' by Peter Blakeley ( 1990 ) `` I Do n't Wanna Be with Nobody But You '' by Absent Friends ( 1991 ) `` Treaty ( Filthy
Lucre Remix ) '' by Yothu
</item 9>

<item 10>
All I Want for Christmas Is You, a Night of Joy and Festivity
During the Australasian leg , Carey announced that she would take up residency at the Beacon Theatre in the New York City borough of Manhattan to be performed
annually in December , as a twentieth anniversary celebration of the release of her first Christmas album , Merry Christmas , in 1994 , as well as her second
Christmas album , Merry Christmas II You ( 2010 ) . Carey said in an announcement `` I ca n't imagine being anywhere more special than live on stage , in my
hometown , celebrating with my fans during the Christmas season , my most treasured time of the year , I ca n't wait ! '' Critical reception ( edit ) Jim Farber
of the New York Daily News stated that while Carey `` seemed nervous and out - of - breath , '' the show had `` a strange allure . '' Steven J. Horowitz from
Billboard praised the singer 's first performance at the venue , writing : `` Carey accomplished what she came to do : spread Christmas cheer . '' Jon
Caramanica from The New York Times who also reviewed the first show wrote the singer felt `` utterly at ease '' and commended her engagement with the audience .
</item 10>

<item 11>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ http://www.torontosun.com/2017/07/19/mariah-carey-brings-christmas-concert-series-to-las-vegas Jump up ^
http://windsorstar.com/news/local-news/mariah-carey-cancels-caesars-windsor-show Jump up ^
http://www.etonline.com/mariah-carey-cancels-first-shows-christmas-concert-due-respiratory-infection-91147 Jump up ^
http://www.billboard.com/articles/columns/pop/8038463/mariah-carey-cancels-shows-christmas-tour Jump up ^
http://metro.co.uk/2017/11/25/mariah-carey-cancels-more-christmas-tour-shows-for-a-few-extra-days-rest-7107422/ Jump up ^ http://www.eonline.
</item 11>

<item 12>
All I Want for Christmas Is You, a Night of Joy and Festivity
195 / 74,089 ( 93 % ) $7,335,589 Cancelled shows ( edit ) Date Venue City Country Reason 2017 November 17 , 2017 Caesars Windsor Windsor Canada `` Artist
illness '' ( Upper respiratory infection ) November 18 , 2017 Chicago Theatre Chicago United States November 20 , 2017 Sands Bethlehem Event Center Bethlehem
November 21 , 2017 Seneca Niagara Events Center Niagara Falls November 22 , 2017 Hard Rock Rocksino Northfield Park Cleveland November 24 , 2017 MGM National
Harbor Washington , D.C. November 25 , 2017 Borgata Hotel Casino & Spa Atlantic City November 28 , 2017 Beacon Theatre New York City December 1 , 2017
References ( edit ) Jump up ^ Lopez , Francisco ( October 31 , 2014 ) . `` Mariah Carey 's ' All I Want For Christmas Is You ' performance at the Beacon NYC ''
. AXS.com . Retrieved January 28 , 2015 . Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) .
</item 12>

<item 13>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) . `` Mariah Carey sets holiday shows at Beacon Theatre '' . Newsday . Retrieved January 28 , 2015 . ^ Jump up to
: Farber , Jim ( December 15 , 2014 ) . `` Mariah Carey overdoes herself at wavering Beacon Theatre show : concert review '' . Daily News . New York . Retrieved
January 28 , 2015 . ^ Jump up to : Stern , Bradley ( August 18 , 2014 ) . `` Mariah Carey Announces ' The Elusive Chanteuse Show ' : See The First Tour Dates ''
. Idolator . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Brandle , Lars ( September 18 , 2014 ) . `` Mariah
Carey Announces ' Elusive Chanteuse ' Tour of Australia '' . Billboard . Archived from the original on October 6 , 2017 .
</item 13>

<item 14>
All I Want for Christmas Is You, a Night of Joy and Festivity
All I Want for Christmas is You , a Night of Joy and Festivity - wikipedia All I Want for Christmas is You , a Night of Joy and Festivity Jump to : navigation ,
search All I Want for Christmas Is You , a Night of Joy and Festivity Residency by Mariah Carey Location North America Europe Venue Various Associated albums
Merry Christmas & Merry Christmas II You Start date December 15 , 2014 ( 2014 - 12 - 15 ) End date December 22 , 2017 ( 2017 - 12 - 22 ) Legs 6 No.
</item 14>

<item 15>
All I Want for Christmas Is You, a Night of Joy and Festivity
Billboard . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Gamboa , Glen ( October 31 , 2014 ) . `` Mariah Carey
sets holiday shows at Beacon Theatre '' . Newsday . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . Jump up ^ Smith , Courtney E.
( November 3 , 2014 ) . `` Mariah Carey Announces NYC Christmas Concerts '' . Radio.com . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . Jump up ^ Horowitz , Steven J. ( December 16 , 2014 ) . `` Mariah Carey Brings Christmas Cheer to NYC 's Beacon Theater '' . Billboard . Retrieved
January 28 , 2015 . Jump up ^ Caramanica , Jon ( December 16 , 2014 ) .
</item 15>

<item 16>
All I Want for Christmas Is You, a Night of Joy and Festivity
wikipedia.org/w/index.php?title=All_I_Want_for_Christmas_Is_You,_a_Night_of_Joy_and_Festivity&oldid=819618785 '' Categories : 2014 concert residencies 2015
concert residencies 2016 concert residencies 2017 concert residencies Mariah Carey concert residencies Christmas music Hidden categories : Pages using div col
with deprecated parameters Talk Contents About Wikipedia Español Bahasa Indonesia Português Edit links This page was last edited on 10 January 2018 , at 10 : 27
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
All I Want for Christmas Is You, a Night of Joy and Festivity
`` Christmas ( Baby Please Come Home ) '' `` Silent Night '' `` Joy to the World '' `` When Christmas Comes '' `` Here Comes Santa Claus ( Right Down Santa
Claus Lane ) '' / `` Housetop Celebration '' `` Christmas Time Is in the Air Again '' `` O Holy Night '' `` Emotions '' `` We Belong Together '' `` Hero '' ``
All I Want for Christmas Is You '' Guest performers John Legend joined Carey to perform `` When Christmas Comes '' at the December 7 , 2016 , show . Legend is
featured on the single release studio version of the track . R Kelly joined Carey to perform a cover of Nat King Cole 's song `` The Christmas Song '' at the
December 8 , 2016 , show . Jussie Smollett joined Carey to perform `` Christmas Time Is in the Air Again '' on December 17 , 2016 . Residency dates ( edit )
Date Venue City Country Sellouts / Shows Attendance / Capacity Revenue Leg 1 -- North America December 15 , 2014 Beacon Theatre New York City United States 6 /
6 16,196 / 16,
</item 17>

<item 18>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Lee , Ashley ( December 19 , 2014 ) . `` Mariah Carey Basks in Christmas Chart Reign at NYC 's Beacon Theater : Concert Review '' . The Hollywood
Reporter . Retrieved January 28 , 2015 . Jump up ^
http://www.etonline.com/news/204548_john_legend_makes_a_surprise_appearance_at_mariah_carey_nyc_concert_watch/ Jump up ^
http://www.rap-up.com/2016/12/09/mariah-carey-r-kelly-perform-the-christmas-song/ Jump up ^ `` Current Boxscore '' . Archived from the original on January 17 ,
2017 . Jump up ^ `` Current Boxscore '' . Archived from the original on January 1 , 2018 . Jump up ^ `` Current Boxscore '' . Archived from the original on
January 10 , 2018 . Jump up ^ http://www.torontosun.
</item 18>

<item 19>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Caramanica , Jon ( December 16 , 2014 ) . `` A Diva and a Holiday , Intertwined '' . The New York Times . Retrieved January 28 , 2015 . Jump up ^ ``
Mariah Carey kicks off Christmas extravaganza in NYC '' . Rap - Up . December 16 , 2014 . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . ^ Jump up to : `` Billboard Boxscore : : Current Scores '' . Billboard . January 28 , 2015 . Archived from the original on January 28 , 2015 . ^ Jump up
to : Goodman , Jessica ( October 9 , 2015 ) . `` Mariah Carey announces second annual Christmas concert series '' . E ! News . Retrieved October 16 , 2015 .
Jump up ^ Lee , Ashley ( December 19 , 2014 ) .
</item 19>

<item 20>
All I Want for Christmas Is You, a Night of Joy and Festivity
2016 December 16 , 2016 December 17 , 2016 Leg 4 -- North America December 2 , 2017 Beacon Theatre New York City United States N / A N / A N / A December 4 ,
2017 December 5 , 2017 Leg 5 -- Europe December 9 , 2017 AccorHotels Arena Paris France N / A N / A N / A December 10 , 2017 Manchester Arena Manchester England
December 11 , 2017 The O2 Arena London 0 / 1 15,074 / 16,290 ( 92 % ) $1,525,000 Leg 6 -- North America December 14 , 2017 The Colosseum at Caesars Palace Las
Vegas United States 0 / 5 14,533 / 17,434 ( 83 % ) $1,897,495 December 16 , 2017 December 17 , 2017 December 20 , 2017 December 22 , 2017 Total 13 / 21 69,195 /
74,089 ( 93 % ) $7,
</item 20>
=== END ITEM id=916cfb7ec86aec84 ===

=== ITEM id=3fb0c109fb0a2845 ===
Gold sentences and facts:
Sentence 0: The Rhine -- Herne Canal ( German : Rhein - Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks . The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′ 1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿ 51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) .
  Fact 0.0: The Rhine-Herne Canal (German: Rhein-Herne-Kanal) is a transportation canal.
  Fact 0.1: The Rhine-Herne Canal is 45.6 kilometres long (28.3 miles).
  Fact 0.2: The Rhine-Herne Canal is in the Ruhr area of North Rhine-Westphalia, Germany.
  Fact 0.3: The Rhine-Herne Canal has five canal locks.
  Fact 0.4: The canal was built over a period of eight years, from 5 April 1906 to 14 July 1914.
  Fact 0.5: The canal connects the harbour in Duisburg on the Rhine with the Dortmund-Ems Canal near Henrichenburg.
  Fact 0.6: The Duisburg harbour is at coordinates 51°26′59″N 6°46′1″E.
  Fact 0.7: The Henrichenburg end is at coordinates 51°37′1″N 7°19′19″E.
  Fact 0.8: The canal follows the valley of the Emscher.
  Fact 0.9: The canal was widened in the 1980s.
  Fact 0.10: The Rhein-Herne canal ship was designed specifically for this canal.
  Fact 0.11: The Rhein-Herne canal ship normally has a capacity of about 1300 to 1350 tons.
  Fact 0.12: The Rhein-Herne canal ship has a maximum draft of 2.50 metres (8.2 ft).
  Fact 0.13: The Rhein-Herne canal ship has a length of approximately 80 metres (260 ft).
  Fact 0.14: The Rhein-Herne canal ship has a maximum beam of 9.50 metres (31.2 ft).

Retrieved items:
<item 1>
Rhine–Herne Canal
The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′
1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿
51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s .
</item 1>

<item 2>
Rhine–Herne Canal
A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening . Instead of the old sluice of 165 metres ( 541 ft ) in length and
10 metres ( 33 ft ) in breadth a new sluice chamber with a usable length of 190 metres ( 620 ft ) and a breadth of 12 metres ( 39 ft ) were commissioned , so
that bigger ships with lighters ( barges ) as specified in Euro class II can pass through the sluice gates . Ports ( edit ) Duisburg ( edit ) Main article :
Duisburg § Duisburg Port The canal begins in Duisburg along with the Schifffahrtskanal ; connected to land by three bays of the Kanalhafen , and to the rest of
the world via the Rhine . The Rhine - Herne Canal headquarters is in the Meiderich district of Duisburg , it serves as the water and shipping management canal
and its locks from Essen to Herne . From here maintenance and repair work are organised and performed .
</item 2>

<item 3>
Rhine–Herne Canal
The main product dealt with here is pitch obtained from coal tar from the refining of coal . The port has a Pneumatic barrier . Port Luck ( edit ) Port Luck
Port Luck ( Hafen Luck ) belongs to the construction and building materials company Luck located on the east bank , a little more than 2 kilometres upstream of
Rütgers Chemicals . Port Marmorit ( edit ) Port marmorit with its single fixed crane Port Marmorit ( Hafen Marmorit ) is the port of cement and lime mortar
manufacturer and distributor Marmorit Knauf GmbH located north of a disused canal side channel and just north of the bridge carrying Wartburgstraße (
Wartburgstreet ) . The actual facility consists of little more than a pier . Waltrop lock park ( edit ) Here after 45.6 kilometres ( 28.3 mi ) ends ( or begins
) the Rhine -- Herne Canal , which meets the Dortmund - Ems canal ( at the 14.7 - kilometre mark ) near the old Henrichenburg boat lift ( replaced in 1962 by a
newer lock , and in 1989 by a new larger lock ) .
</item 3>

<item 4>
Rhine–Herne Canal
The 6,900 - square - metre ( 1.7 - acre ) harbor basin was built from 1897 to 1898 when the section of the canal ( the then branch channel of the Dortmund - Ems
Canal ) , was already flooded . In 1912 , at the colliery port handled 360,096 tonnes of goods . In 1913 the docks expanded . Because of mining subsidence by
1954 the quaywall had to be increased by 2.50 metres ( 8.2 ft ) . In the 1980s , it was leased to Automobil - und Motorbootsport - Club Castrop - Rauxel e . V (
The car and motorboat club of Castrop - Rauxel ) and is used from recreational boating , being no longer used by Ruhrkohle AG , and contains many small boats .
The former mine railway , which starts at the harbour is now a walking and biking trail .
</item 4>

<item 5>
Rhine–Herne Canal
From here maintenance and repair work are organised and performed . Oberhausen marina ( edit ) The Oberhausen marina is a yacht port opened in 2004 in close
proximity to the CentrO shopping centre . The port has a water depth of 2.5 metres ( 8.2 ft ) and over 13 bridges . Also at the Oberhausen marina are the
attractions Sealife Oberhausen and Oberhausen Modellbahn World . City port of Essen ( edit ) The Stadthafen Essen ( City port of Essen ) is the youngest port on
the Rhine -- Herne Canal opened in 1934 by the city of Essen , and operated since 1987 by Stadtwerke Essen .
</item 5>

<item 6>
Rhine–Herne Canal
Rhine -- Herne canal - wikipedia Rhine -- Herne canal Jump to : navigation , search View from the Gasometer Oberhausen The Rhine -- Herne Canal ( German : Rhein
- Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks .
</item 6>

<item 7>
Rhine–Herne Canal
The industrial port is ~ 900 by 60 metres ( 2,950 by 200 ft ) and the trading port ~ 500 by 75 metres ( 1,640 by 246 ft ) . A private railway of length 18.4
kilometres ( 11.4 mi ) is operated which is linked to the tracks of the Deutsche Bahn Formerly the port dealt mainly with coal and mining products , now the
port is a major hub for petroleum products and second - largest inland port for cereals in North Rhine - Westphalia . It is operated by the Gelsenkirchener
Logistik - , Hafen - und Servicegesellschaft ( Gelsenkirchener logistics , harbour and service company . ) a subsidiary of Stadtwerke Gelsenkirchen . Port
Grimberg ( edit ) The port at Grimberg Hafen Grimberg ( Port Grimberg ) is on the south canal bank in Gelsenkirchen , near the city boundary to Herne . It was
named after the nearby Castle Grimberg , of which today only the foundations remain .
</item 7>

<item 8>
Rhine–Herne Canal
google.co.uk Jump up ^ Hafen Victor route-industriekultur.de Jump up ^ Hafen Marmorit is about 1km upstream from Hafen Luck Jump up ^ Schleusenpark Waltrop
Waltrop lock park route-industriekultur.de Coordinates : 51 ° 31 ′ 52 '' N 7 ° 3 ′ 25 '' E ﻿ / ﻿ 51.53111 ° N 7.05694 ° E ﻿ / 51.53111 ; 7.05694 Retrieved from
`` https://en.wikipedia.org/w/index.php?title=Rhine -- Herne_Canal&oldid = 778835668 '' Categories : Canals in Germany Federal waterways in Germany Canals
opened in 1914 Ruhr basin Hidden categories : Articles containing German - language text Articles to be expanded from December 2009 All articles to be expanded
Articles using small message boxes Coordinates on Wikidata Use dmy dates from January 2011 Talk Contents About Wikipedia Deutsch Esperanto Français Nederlands
Polski Русский Edit links This page was last edited on 5 May 2017 ,
</item 8>

<item 9>
Rhine–Herne Canal
Ports Wanne west and Wanne east ( edit ) See also : Wanne - Herner Eisenbahn und Hafen Like many other the port of Westhafen Wanne ( Wanne west harbour ) was
originally built for the mutual benefit of the mines and canal , with a railway connecting the two . Today the quayside still has coal traffic and associated
industries . The docks of the port at Wanner West were filled in to make room for the Güterverkehrszentrum Emscher - a logistics ( road , rail and river )
centre working in association with other companies . The Wanne - Herner Eisenbahn und Hafen GmbH ( WHE ) operates both the remaining canal side docks and the
associated railway . The Osthafen Wanne ( Port Wanne east ) are also operated by the WHE ; the ports and rail link serves a major scrap metal works . City port
of Recklinghausen ( edit ) Recklinghausen port ( 2008 ) grain terminal Originally the city of Recklinghausen had no access to the canal ; through an exchange of
land with the city of Herne the city gained access to the canal .
</item 9>

<item 10>
Graph query row:
city: Gelsenkirchen
relationship: RELATED_TO
canal: Rhine–Herne Canal
</item 10>

<item 11>
Rhine–Herne Canal
Jump up ^ Stadthafen Essen route-industriekultur.de Jump up ^ Hafen Gelsenkirchen hafen-ge.de Jump up ^ Stadthafen Gelsenkirchen route-industriekultur.de Jump
up ^ Hafen Grimberg und Erzbahn route-industrielkultur.de ^ Jump up to : Westhafen Wanne is more clearly on the north bank of the canal , with Osthafen Wanne
almost directly opposite on the south bank . Both are just east of the Schleuse Wanne - Eickel ( Wanne - Eickel lock ) Jump up ^ In German the port is named
Stadthafen Recklinghausen ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost
multimap.com ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost maps.google.co.uk Jump
up ^ Hafen Victor route-industriekultur.
</item 11>

<item 12>
Rhine–Herne Canal
It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a
maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) . Originally the Rhine -
Herne canal ended in Herne , where it met a branch of the Dortmund - Ems - Kanal running from Henrichenburg to Herne , the intersection situated just above the
East Herne lock . After the closure of the last part of the Henrichenburg to Herne canal , the Henrichenburg - Herne section of the Dortmund - Ems was added to
the Rhein - Herne Canal .
</item 12>

<item 13>
Rhine–Herne Canal
The port consists of a doubled sided canal side quay together with a harbour port at right angles onto the canal , which together form a water area of 63,000
square metres ( 680,000 sq ft ) with associated dock - land of 300,000 square metres ( 3,200,000 sq ft ) The dock handles bulk goods such as solid mineral fuels
, petroleum and chemical products , stone , earth and iron and steel as well as recyclable materials , and is an important transhipment point . City port of
Gelsenkirchen ( edit ) The port of Gelsenkirchen The port of the city of Gelsenkirchen ( Stadthafen Gelsenkirchen ) was opened in July 1914 and is the oldest
port on the Rhine -- Herne Canal . The port has two docks branched from the canal situated just east of the lock at Gelsenkirchen and has a water surface of
117,800 square metres ( 1,268,000 sq ft ) .
</item 13>

<item 14>
Rhine–Herne Canal
In recent decades , the port was abandoned . However through the actions of the company ' United Mills ' grain shipments were made using a mobile crane . Since
late 2007 , the port has expanded and a grain loading plant installed : new mills and silos have been installed . Port of the Frederick the Great mine ( edit )
The Hafen der Zeche Friedrich der Große ( Frederick the Great mine port ) is directly south of the Port of the King Ludwig mine , as of 2009 the port is the
site of an industrial estate named the Industriegebeit Friedrich der Große . The harbour which is cut parallel to the canal is still extant , but without fixed
infrastructure , cranes etc . Port of the King Ludwig mine ( edit ) The Hafen der Zeche König Ludwig served the coal transported from , and deliveries to the
former King Ludwig mine . It is located at kilometer 38 of the canal , just upstream of the Herne Ost lock , on the north bank opposite the Hafen der Zeche
Friedrich der Große ( Frederick the Great mine port ) .
</item 14>

<item 15>
Rhine–Herne Canal
As well as this , water from the Lippe river to the east is brought in through the Datteln - Hamm Canal . Locks ( edit ) This section needs expansion . You can
help by adding to it . ( December 2009 ) Duisburg - Meiderich sluicegate ( edit ) In 1980 the current sluicegate was completed , including a 24 - metre - high (
79 ft ) under-gate and control platform , which has now become a visible yellow landmark in the Ruhr landscape . The intended harbour of the old lock is today
underwater and part of the foundations of the canal walls . This harbour was meant to be a possible spot for the eventual significant reconstruction of the lock
, but it was never used for this purpose . A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening .
</item 15>

<item 16>
Rhine–Herne Canal
The former mine railway , which starts at the harbour is now a walking and biking trail . Port Victor ( edit ) Looking east - northeast towards Port Victor on
the Rhine - Herne Canal The Victor Harbor ( Hafen Victor ) was created to serve the former colliery ' Victor ' which finished all operations in 1973 . The port
is in the city of Castrop - Rauxel in the vicinity of Schloss Bladenhorst ( Castle ' Blade Horst ' ) , about 2 kilometres ( 1.2 mi ) upstream from the Hafen der
Zeche Friedrich der Große also on the south bank . Today the port still handles coal with the help of two gantry cranes . Port Rütgers ( edit ) Looking east
towards Port Rütgers Port Rütgers ( Hafen Rütgers ) is the port of Rütgers Chemicals ( founded by Julius Rütgers ) and is about 500 metres ( 1,600 ft ) upstream
of the Port Victor on the east side of the canal after the canal makes a slight bend to the north . The main product dealt with here is pitch obtained from coal
tar from the refining of coal .
</item 16>

<item 17>
Rhine–Herne Canal
Contents ( hide ) 1 Water system 2 Locks 2.1 Duisburg - Meiderich sluicegate 3 Ports 3.1 Duisburg 3.2 Oberhausen marina 3.3 City port of Essen 3.4 City port of
Gelsenkirchen 3.5 Port Grimberg 3.6 Ports Wanne west and Wanne east 3.7 City port of Recklinghausen 3.8 Port of the Frederick the Great mine 3.9 Port of the
King Ludwig mine 3.10 Port Victor 3.11 Port Rütgers 3.12 Port Luck 3.13 Port Marmorit 3.14 Waltrop lock park 4 Ecosystem 5 Cities 6 References and notes Water
system ( edit ) The distribution of water in the canal is realised through five pump stations . Located at Duisburg - Meiderich , Oberhausen , Gelsenkirchen ,
Wanne - Eickel and East Herne , they pump water from the Rhine into the canal at each stage .
</item 17>

<item 18>
Rhine–Herne Canal
at 13 : 49 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Rhine–Herne Canal
It was named after the nearby Castle Grimberg , of which today only the foundations remain . Built in 1914 by the Gelsenkirchener Bergwerks AG ( GBAG ) to
provide a link to the GBAG mines of Rheinelbe , Alma and Pluto as well as supplying the ironworks of ' Schalker group ' with imported ore . Around the same time
, and up to 1929 the industrial railway of Erzbahn was built , serving the Schalker and Bochum group iron and steelworks . Between 1937 and 1968 Grimberg
harbour was one of the major ports on the canal . In 1968 steel production at the southern end of the Erzbahn at Bochum ended , in 1982 the Schalker works
closed - with this the use of the port for transport of iron ore ended . Such was the emphasis on iron ore that much of the port now stands empty , part of it
nowadays is used for the processing of recycled materials for the building industry , as well as a storage facility .
</item 19>

<item 20>
Rhine–Herne Canal
The terminal is used as a mooring for pleasure craft . It forms part of the Waltrop lock park . Ecosystem ( edit ) Fish that inhabit the canal include European
eel , European carp , zander , carp bream , common roach and common rudd , as well as the less common pike and rainbow trout . Cities ( edit ) Duisburg
Oberhausen Essen Bottrop Gelsenkirchen Herne Recklinghausen Castrop - Rauxel Waltrop Datteln Wikimedia Commons has media related to Rhein - Herne - Kanal .
References and notes ( edit ) Jump up ^ Route A42 of the Federal Motorways now partly follows the route of the disused canal , ie . the section from the port at
the Friedrich der Große coal mine to Bahnhofstraße in Herne .
</item 20>
=== END ITEM id=3fb0c109fb0a2845 ===
