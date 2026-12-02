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

=== ITEM id=ec1b7df92a3ee38b ===
Gold sentences and facts:
Sentence 0: Human fertilization is the union of a human egg and sperm , usually occurring in the ampulla of the fallopian tube . The result of this union is the production of a zygote cell , or fertilized egg , initiating prenatal development . Scientists discovered the dynamics of human fertilization in the nineteenth century .
  Fact 0.0: Human fertilization is the union of a human egg and sperm.
  Fact 0.1: Human fertilization usually occurs in the ampulla of the fallopian tube.
  Fact 0.2: The result of the union of a human egg and sperm is a zygote cell, also called a fertilized egg.
  Fact 0.3: The union of a human egg and sperm initiates prenatal development.
  Fact 0.4: Scientists discovered the dynamics of human fertilization in the nineteenth century.
Sentence 1: The process of fertilization involves a sperm fusing with an ovum . The most common sequence begins with ejaculation during copulation , follows with ovulation , and finishes with fertilization . Various exceptions to this sequence are possible , including artificial insemination , in vitro fertilization , external ejaculation without copulation , or copulation shortly after ovulation . Upon encountering the secondary oocyte , the acrosome of the sperm produces enzymes which allow it to burrow through the outer jelly coat of the egg . The sperm plasma then fuses with the egg 's plasma membrane , the sperm head disconnects from its flagellum and the egg travels down the Fallopian tube to reach the uterus .
  Fact 1.0: The process of fertilization involves a sperm fusing with an ovum.
  Fact 1.1: The most common sequence of fertilization begins with ejaculation during copulation.
  Fact 1.2: The most common sequence of fertilization is followed by ovulation.
  Fact 1.3: The most common sequence of fertilization finishes with fertilization.
  Fact 1.4: Various exceptions to the most common sequence of fertilization are possible.
  Fact 1.5: One exception to the sequence of fertilization is artificial insemination.
  Fact 1.6: One exception to the sequence of fertilization is in vitro fertilization.
  Fact 1.7: One exception to the sequence of fertilization is external ejaculation without copulation.
  Fact 1.8: One exception to the sequence of fertilization is copulation shortly after ovulation.
  Fact 1.9: Upon encountering the secondary oocyte, the acrosome of the sperm produces enzymes.
  Fact 1.10: The enzymes from the acrosome of the sperm allow the sperm to burrow through the outer jelly coat of the egg.
  Fact 1.11: The sperm plasma fuses with the egg's plasma membrane.
  Fact 1.12: The sperm head disconnects from its flagellum.
  Fact 1.13: The egg travels down the Fallopian tube to reach the uterus.

Retrieved items:
<item 1>
Superfecundation
Contents ( hide ) 1 Conception 2 Heteropaternal superfecundation in mammals 3 Cases involving superfecundation 4 See also 5 References 6 Further reading
Conception ( edit ) Superfecundation most commonly happens within hours or days of the first instance of fertilization with ova released during the same cycle .
The time window when eggs are able to be fertilized is small . Sperm cells can live inside a female 's body for four to five days . Once ovulation occurs , the
egg remains viable for 12 -- 48 hours before it begins to disintegrate . Thus , the fertile period can span five to seven days . Ovulation is usually suspended
during pregnancy to prevent further ova becoming fertilized and to help increase the chances of a full - term pregnancy . However , if an ovum is released after
the female was already impregnated when previously ovulating , a chance of a second pregnancy occurs , albeit at a different stage of development . This is
known as superfetation .
</item 1>

<item 2>
Human fertilization
doi : 10.1016 / j. jpeds. 2004.07. 010 . External links ( edit ) Fertilization ( Conception ) ( hide ) Human physiology of sexual reproduction Menstrual cycle
Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium
oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination
Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation
( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset
hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary --
gonadal axis Hypothalamic
</item 2>

<item 3>
Human fertilization
Fusion ( edit ) Fertilization and implantation in humans . After the sperm enters the cytoplasm of the oocyte ( also called ovocyte ) , the tail and the outer
coating of the sperm disintegrate and the cortical reaction takes place , preventing other sperm from fertilizing the same egg . The oocyte now undergoes its
second meiotic division producing the haploid ovum and releasing a polar body . The sperm nucleus then fuses with the ovum , enabling fusion of their genetic
material . Cell membranes ( edit ) The fusion of cell membranes of the secondary oocyte and sperm takes place . Transformations ( edit ) In preparation for the
fusion of their genetic material both the oocyte and the sperm undergo transformations as a reaction to the fusion of cell membranes . The oocyte completes its
second meiotic division . This results in a mature ovum . The nucleus of the oocyte is called a pronucleus in this process , to distinguish it from the nuclei
that are the result of fertilization . The sperm 's tail and mitochondria degenerate with the formation of the male pronucleus . This is why all mitochondria in
humans are of maternal origin .
</item 3>

<item 4>
Human fertilization
1 Cortical reaction 2 Fusion 2.1 Cell membranes 2.2 Transformations 2.3 Replication 2.4 Mitosis 3 Fertilization age 4 Diseases 5 See also 6 References 7
External links Anatomy ( edit ) Corona radiata ( edit ) The sperm binds through the corona radiata , a layer of follicle cells on the outside of the secondary
oocyte . Fertilization occurs when the nucleus of both a sperm and an egg fuse to form a diploid cell , known as zygote . The successful fusion of gametes forms
a new organism . Cone of attraction and perivitelline membrane ( edit ) Where the spermatozoon is about to pierce , the yolk ( ooplasm ) is drawn out into a
conical elevation , termed the cone of attraction or reception cone . Once the spermatozoon has entered , the peripheral portion of the yolk changes into a
membrane , the perivitelline membrane , which prevents the passage of additional spermatozoa .
</item 4>

<item 5>
Human fertilization
In a reference group representing all women , the 95 % prediction interval of the LMP - to - ovulation is 8.2 to 20.5 days . The average time to birth has been
estimated to be 268 days ( 38 weeks and two days ) from ovulation , with a standard deviation of 10 days or coefficient of variation of 3.7 % . Fertilization
age is sometimes used postnatally ( after birth ) as well to estimate various risk factors . For example , it is a better predictor than postnatal age for risk
of intraventricular hemorrhage in premature babies treated with extracorporeal membrane oxygenation . Diseases ( edit ) Various disorders can arise from defects
in the fertilization process . Polyspermy results from multiple sperm fertilizing an egg . However , some researchers have found that in rare pairs of fraternal
twins , their origin might have been from the fertilization of one egg cell from the mother and eight sperm cells from the father . This possibility has been
investigated by computer simulations of the fertilization process .
</item 5>

<item 6>
Gamete
: A Guide to Biology W / Prep - U . Macmillan . pp. 237 -- . ISBN 978 - 1 - 4292 - 2318 - 8 . Retrieved 8 October 2010 . ^ Jump up to : Newson , AJ ; Smajdor ,
AC ( 2005 ) . `` Artificial gametes : new paths to parenthood ? '' . Journal of Medical Ethics. 31 : 184 -- 186 . doi : 10.1136 / jme. 2003.004986 . Retrieved
26 February 2015 . ^ Jump up to : Sparrow , Robert ( 4 April 2013 ) . `` In vitro eugenics '' . Journal of Medical Ethics . doi : 10.1136 / medethics - 2012 -
101200 . Retrieved 8 March 2015 .
</item 6>

<item 7>
Gamete
( hide ) Human physiology of sexual reproduction Menstrual cycle Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis (
spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual
intercourse Masturbation Erection Orgasm Ejaculation Insemination Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span
Prenatal development / Sexual dimorphism / Sexual differentiation ( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche Adrenarche )
Maternal age / Paternal age Climacteric ( Menopause Late - onset hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary Reproductive
endocrinology and infertility Hypothalamic -- pituitary -- gonadal axis Hypothalamic -- pituitary -- prolactin axis Andrology Hormone Breast Thelarche Breast
development Lactation Breastfeeding Retrieved from `` https://en.wikipedia.
</item 7>

<item 8>
Gamete
When mature the haploid ovule produces the female gamete which are ready for fertilization . The male haploid is pollen and is produced by the anther , when
pollen lands on a mature stigma of a flower it grows a pollen tube down into the flower . The haploid pollen then produces sperm by mitosis and releases them
for fertilization . Notes and references ( edit ) Jump up ^ `` gamete '' . Online Etymology Dictionary . Jump up ^ Marshall , A.M. 1893 . Vertebrate embryology
: a text - book for students and practitioners . GP Putnam 's Sons . Jump up ^ Yeung , C. , M. Anapolski , M. Depenbusch , M. Zitzmann , and T. Cooper . 2003 .
`` Human sperm volume regulation . Response to physiological changes in osmolality , channel blockers and potential sperm osmolytes . '' Human Reproduction 18 :
1029 . ^ Jump up to : Jay Phelan ( 30 April 2009 ) . What Is Life ? : A Guide to Biology W / Prep - U . Macmillan . pp.
</item 8>

<item 9>
Gamete
Oogenesis is the process of female gamete formation in animals . This process involves meiosis ( including meiotic recombination ) occurring in the diploid
primary oocyte to produce the haploid ovum ( gamete ) . Spermatogenesis is the process of male gamete formation in animals . This process also involves meiosis
( including meiotic recombination ) occurring in the diploid primary spermatocyte to produce the haploid spermatozoon ( gamete ) . Contents ( hide ) 1
Dissimilarity 2 Sex determination in humans and birds 3 Artificial gametes 4 Plants 5 Notes and references Dissimilarity ( edit ) In contrast to a gamete , the
diploid somatic cells of an individual contain one copy of the chromosome set from the sperm and one copy of the chromosome set from the egg cell ; that is ,
the cells of the offspring have genes expressing characteristics of both the father and the mother . A gamete 's chromosomes are not exact duplicates of either
of the sets of chromosomes carried in the diploid chromosomes , and often undergo random mutations resulting in modified DNA ( and subsequently , new proteins
and phenotypes ) .
</item 9>

<item 10>
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 10>

<item 11>
Human fertilization
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 11>

<item 12>
Human fertilization
This possibility has been investigated by computer simulations of the fertilization process . See also ( edit ) Spontaneous conception , the unassisted
conception of a subsequent child after prior use of assisted reproductive technology References ( edit ) Jump up ^ Garrison , Fielding . An Introduction to the
History of Medicine , pages 566 - 567 ( Saunders 1921 ) . Jump up ^ `` Archived copy '' . Archived from the original on 2011 - 12 - 22 . Retrieved 2016 - 01 -
24 . Jump up ^ http://www.americanpregnancy.org/preventingpregnancy/pregnancyfaqmyths.html Jump up ^ Lawyers Guide to Forensic Medicine SBN 978 - 1 - 85941 -
159 - 9 By Bernard Knight - Page 188 `` Pregnancy is well known to occur from such external ejaculation ... '' Jump up ^ `` Fertilization of the Ovum '' . Gray
's Anatomy . Retrieved 2010 - 10 - 16 . Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 .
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
Gamete
In species that produce two morphologically distinct types of gametes , and in which each individual produces only one type , a female is any individual that
produces the larger type of gamete -- called an ovum ( or egg ) -- and a male produces the smaller tadpole - like type -- called a sperm . In short a gamete is
an egg ( female gamete ) or a sperm ( male gamete ) . This is an example of anisogamy or heterogamy , the condition in which females and males produce gametes
of different sizes ( this is the case in humans ; the human ovum has approximately 100,000 times the volume of a single human sperm cell ) . In contrast ,
isogamy is the state of gametes from both sexes being the same size and shape , and given arbitrary designators for mating type . The name gamete was introduced
by the Austrian biologist Gregor Mendel . Gametes carry half the genetic information of an individual , one ploidy of each type , and are created through
meiosis . Oogenesis is the process of female gamete formation in animals .
</item 14>

<item 15>
Human fertilization
Human fertilization - wikipedia Human fertilization Jump to : navigation , search Part of a series on Human growth and development Stages Human embryogenesis
Fetus Infant Toddler Early childhood Child Preadolescence Adolescence Adult Middle age Old age Biological milestones Fertilization Childbirth Walking Language
acquisition Puberty Menopause Ageing Death Development and psychology Pre - and perinatal Infant and child Adolescent Youth Young adult Adult Maturity
Developmental stage theories Attachment Ecological Psychosocial Psychosexual development Moral Cognitive Cultural - historical Evolutionary Human body portal
The acrosome reaction for a sea urchin , a similar process . Note that the picture shows several stages of one and the same spermatozoon - only one penetrates
the ovum Illustration depicting ovulation and fertilization . Human fertilization is the union of a human egg and sperm , usually occurring in the ampulla of
the fallopian tube . The result of this union is the production of a zygote cell , or fertilized egg , initiating prenatal development . Scientists discovered
the dynamics of human fertilization in the nineteenth century . The process of fertilization involves a sperm fusing with an ovum .
</item 15>

<item 16>
Human fertilization
As a population , sperm cells have on average 50 % genome similarity so the premature acrosomal reactions aid fertilization by a member of the same cohort . It
may be regarded as a mechanism of kin selection . Recent studies have shown that the egg is not passive during this process . Cortical reaction ( edit ) Once
the sperm cells find their way past the zona pellucida , the cortical reaction occurs . Cortical granules inside the secondary oocyte fuse with the plasma
membrane of the cell , causing enzymes inside these granules to be expelled by exocytosis to the zona pellucida . This in turn causes the glyco - proteins in
the zona pellucida to cross-link with each other -- i.e. the enzymes cause the ZP2 to hydrolyse into ZP2f -- making the whole matrix hard and impermeable to
sperm . This prevents fertilization of an egg by more than one sperm . The cortical reaction and acrosome reaction are both essential to ensure that only one
sperm will fertilize an egg . Fusion ( edit ) Fertilization and implantation in humans .
</item 16>

<item 17>
Human fertilization
Sperm preparation ( edit ) Further information : Acrosome reaction At the beginning of the process , the sperm undergoes a series of changes , as freshly
ejaculated sperm is unable or poorly able to fertilize . The sperm must undergo capacitation in the female 's reproductive tract over several hours , which
increases its motility and destabilizes its membrane , preparing it for the acrosome reaction , the enzymatic penetration of the egg 's tough membrane , the
zona pellucida , which surrounds the oocyte . Zona pellucida ( edit ) After binding to the corona radiata the sperm reaches the zona pellucida , which is an
extra-cellular matrix of glycoproteins . A special complementary molecule on the surface of the sperm head binds to a ZP3 glycoprotein in the zona pellucida .
This binding triggers the acrosome to burst , releasing enzymes that help the sperm get through the zona pellucida . Some sperm cells consume their acrosome
prematurely on the surface of the egg cell , facilitating the penetration by other sperm cells .
</item 17>

<item 18>
Gamete
Gamete - wikipedia Gamete Jump to : navigation , search Part of a series on Sex Biological terms Sexual dimorphism Sexual differentiation Feminization
Virilization Sex - determination system XY X0 ZW Z0 Temperature - dependent Haplodiploidy Heterogametic sex Homogametic sex Sex chromosome X chromosome Y
chromosome Testis - determining factor Hermaphrodite Sequential hermaphroditism Intersex Sexual reproduction Evolution of sexual reproduction Anisogamy Isogamy
Germ cell Meiosis Gametogenesis Spermatogenesis Oogenesis Gamete spermatozoon ovum Fertilization External fertilization Internal fertilization Sexual selection
Plant reproduction Fungal reproduction Sexual reproduction in animals Sexual intercourse Copulation Human reproduction Sexuality Plant sexuality Animal
sexuality Human sexuality Mechanics Differentiation Activity Sex portal Biology portal A gamete ( from Ancient Greek γαμετή gamete from gamein `` to marry '' )
is a haploid cell that fuses with another haploid cell during fertilization ( conception ) in organisms that sexually reproduce .
</item 18>

<item 19>
Superfecundation
Superfecundation - wikipedia Superfecundation Jump to : navigation , search This article needs additional citations for verification . Please help improve this
article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2009 ) ( Learn how and when to remove this template
message ) Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to
twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal
superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two
separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning ,
genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through
artificial insemination .
</item 19>

<item 20>
Human fertilization
Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 . Jump up ^ Angier , Natalie ( 2007 - 06 - 12 ) . `` Sleek , Fast and Focused : The Cells That Make Dad
Dad '' . The New York Times . Jump up ^ Suzanne Wymelenberg , Science and Babies , National Academy Press , page 17 Jump up ^ Richard E. Jones and Kristin H.
Lopez , Human Reproductive Biology , Third Edition , Elsevier , 2006 , page 238 Jump up ^ `` Fertilization : The Cortical Reaction '' . Boundless . Boundless .
Retrieved 14 March 2013 . Jump up ^ Jodar , M. ; Selvaraju , S. ; Sendler , E. ; Diamond , M.P. ; Krawetz , S.A. ; for the Reproductive Medicine Networks ( 2013
) . `` The presence , role and clinical use of spermatozoal RNAs '' . Human Reproduction Update. 19 ( 6 ) : 604 -- 624 .
</item 20>
=== END ITEM id=ec1b7df92a3ee38b ===

=== ITEM id=798dc3bc69b9229c ===
Gold sentences and facts:
Sentence 0: Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.
  Fact 0.0: Ronkonkoma is a major railroad station.
  Fact 0.1: Ronkonkoma is a major transportation hub.
  Fact 0.2: Ronkonkoma is along the Main Line of the Long Island Rail Road.
  Fact 0.3: The Ronkonkoma railroad station is in Ronkonkoma, New York.
Sentence 1: Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.
  Fact 1.0: Ronkonkoma is a hamlet.
  Fact 1.1: Ronkonkoma is a census-designated place (CDP).
  Fact 1.2: Ronkonkoma is on Long Island.
  Fact 1.3: Ronkonkoma is in the Town of Islip.
  Fact 1.4: The Town of Islip is in New York, United States.

Retrieved items:
<item 1>
Riverton, New York
Riverton, New York was a planned community built in 1973 in the town of Henrietta, New York, along the Genesee River.

 Riverton was seventh of the thirteen communities receiving Federal guarantee assistance from HUD as part of their New Communities Program created by the Urban
Growth and New Community Development Act of 1970.

 $12 million was earmarked for the community.

 Riverton was supposed to encompass a 2335 acre land area bordered on the north by the New York State Thruway, on the west by the Genesee River, on the east by
East River Rd., and on the south by the Rush-Henrietta town line, with some development continuing east along Erie Station Rd.

 Original plans called for construction to occur for a 16-year period and eventually house over 25,000 people, with the community including an 18-hole golf
course, 12 swimming pools, 3 artificial lakes, a marina on the Genesee, and commercial and industrial centers.

 However, only a small portion of this was built along Scottsville-West Henrietta Rd.
</item 1>

<item 2>
Rynella, Louisiana
Rynella is an unincorporated community in Iberia Parish, Louisiana, that consists of a few residential dwellings and a volunteer fire department along Highway
329 (also known as the Avery Island Highway).

 The name "Rynella" allegedly is an acronym deriving from the last two letters of the first names of three local women, Rosema"RY", Pauli"NE", and Lei"LA"
McIlhenny (someone eventually adding an extra L to the resulting word).

 They were daughters of Edward Avery McIlhenny, a noted Louisiana conservationist who presided over McIlhenny Company, maker of Tabasco brand pepper sauce at
nearby Avery Island.

 (At one time McIlhenny operated a general store at Rynella and he owned much of the land that now comprises and surrounds the community.)
</item 2>

<item 3>
North Creek Railroad Station
The North Creek Railroad Station is a historic railroad station complex located at North Creek, Warren County, New York.

 The complex consists of the railroad station, the freight house, round house, turntable, and horse barn.

 The station was built in 1874 and is a simple, rectangular, gable roofed building with a broad, overhanging strut-supported roof in the Stick-Eastlake style.

 Its exterior is covered with vertical boards.
</item 3>

<item 4>
Lacona Railroad Station and Depot
Lacona Railroad Station and Depot, also known as New York Central and Hudson River Railroad Station and Depot, is a historic railway depot located at Lacona in
Oswego County, New York.

 It was built in 1891 by the New York Central and Hudson River Railroad.

 It is a small rectangular, one story, gable ended structure.
</item 4>

<item 5>
Long Island Electric Railway
The Long Island Electric Railway was a streetcar company operating in Brooklyn, Queens, and Nassau County, New York, United States between 1894 and 1926.

 The company was partially owned by the Long Island Consolidated Electric Companies, a holding company for the Long Island Rail Road and partially by August
Belmont and the Interborough Rapid Transit Company.

 It connected the east end of the Fulton Street El at Crescent Street station in City Line, Brooklyn with Jamaica, Queens, and ran from there to the Nassau
County line at Queens Village and to Far Rockaway, Queens via Nassau County.

 It also had a connection to Belmont Park.

 The New York and Long Island Traction Company used trackage rights over its line from Crescent Street to Queens Village.
</item 5>

<item 6>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 6>

<item 7>
Jamestown Gateway Train Station
The Jamestown Gateway Train Station, also known as the Jamestown Erie Railroad station, and the Erie-Lackawanna Railroad Station, is a historic train station
located at Jamestown in Chautauqua County, New York.

 Although no longer an active railroad station due to a lack of passenger service in the area after a restoration done in 2011 the building currently serves as
a bus transportation center and community space for Jamestown.

 The first train arrived at Jamestown on August 25, 1860 as part of the Atlantic and Great Western Railroad.
</item 7>

<item 8>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 8>

<item 9>
Ronkonkoma, New York
Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.

 The population of the CDP was 19,082 at the 2010 census.
</item 9>

<item 10>
Anton Media Group
Anton Media Group, formerly Anton Community Newspapers, and also known by its legal name Long Island Community Newspapers, Inc. is a print media company based
in Mineola, NY on Long Island in Nassau County and produces 17 weekly newspapers in Nassau County as well as "Long Island Weekly" and special sections such as
Healthy Living, Camp & School, and Dining Guides.

 Anton Community Newspapers is one of the largest privately owned newspaper companies in New York State.
</item 10>

<item 11>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 11>

<item 12>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 12>

<item 13>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 13>

<item 14>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 14>

<item 15>
Lake Worth station
Lake Worth is a Tri-Rail commuter rail station in Lake Worth, Florida, at the confluence of Lake Worth Road (SR 802) and Interstate 95.

 Opening to service January 9, 1989, parking is available at this station, all of which is beneath I-95 on the south side of Lake Worth Road.
</item 15>

<item 16>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 16>

<item 17>
Ronkonkoma (LIRR station)
Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.

 The station is the eastern terminus of the Ronkonkoma Branch and the western terminus of the out Branch.
</item 17>

<item 18>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 18>

<item 19>
Great Neck, NY, encompasses nine North Hempstead villages/hamlets (~40,000 residents), five ZIP codes and one school district; Saddle Rock is its Blue Ribbon
K–5 school. Floral Park village had 15,863 residents in 2010. Old Country Road serves central Nassau shopping and partly borders Hempstead/North Hempstead. Long
Island’s 75-mile outer barrier separates lagoons from the Atlantic. The Nassau Herald serves Five Towns. Other entries describe
</item 19>

<item 20>
The text surveys historic sites, railways, and local institutions. Savage’s Station was a Civil War supply, hospital, and headquarters site; its farmhouse
burned in 1864, though a nearby 18th-century cemetery remains. Collins Ferry Historic District preserves two farms, a mill, and ferry site. Other entries cover
historic homes and village districts, former and active train stations, the City of New Orleans train, Hudson Reporter, railway museum, and Andrews Geyser. Many
stations are closed or rep
</item 20>
=== END ITEM id=798dc3bc69b9229c ===

=== ITEM id=970b1ed5b5f07ae1 ===
Gold sentences and facts:
Sentence 0: Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
  Fact 0.0: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 0.1: Nooksack Falls is in the North Cascades range of Washington
  Fact 0.2: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 0.3: Deer hunting scenes are associated with Nooksack Falls
Sentence 1: St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok , Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes . Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
  Fact 1.0: St. Theodosius Russian Orthodox Cathedral is in the Tremont neighborhood of Cleveland, Ohio
  Fact 1.1: The name plaque of St. Theodosius Russian Orthodox Cathedral is clearly visible in one scene
  Fact 1.2: Lemko Hall is in Cleveland, Ohio
  Fact 1.3: Lemko Hall is also located in Tremont
  Fact 1.4: The wedding banquet was filmed at Lemko Hall
  Fact 1.5: The name of Lemko Hall is clearly visible in one scene
  Fact 1.6: U.S. Steel Central Furnaces are in Cleveland, Ohio
  Fact 1.7: Opening sequence steel mill scenes are at U.S. Steel Central Furnaces
  Fact 1.8: Patpong, Bangkok, Thailand is the area used to represent Saigon's red light district
  Fact 1.9: Sai Yok is a location in Kanchanaburi Province, Thailand
  Fact 1.10: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 1.11: Nooksack Falls is in the North Cascades range of Washington
  Fact 1.12: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 1.13: Deer hunting scenes are associated with Nooksack Falls
  Fact 1.14: Steubenville, Ohio is a location used for some mill and neighborhood shots
  Fact 1.15: Struthers, Ohio is a location used for external house and long-range road shots
  Fact 1.16: The town's bowling alley is the Bowladrome Lanes
  Fact 1.17: The Bowladrome Lanes are located at 56 State Street, Struthers, Ohio
  Fact 1.18: Weirton, West Virginia is a location used for mill and trailer shots
  Fact 1.19: River Kwai, Thailand is the location of the prison camp and initial Russian roulette scene

Retrieved items:
<item 1>
The Deer Hunter was filmed over six months on an initial $8.5 million budget. To ensure authenticity, cast and crew studied extensive war footage. Clairton
scenes were filmed across eight towns in West Virginia, Pennsylvania, Washington, and Ohio. Meryl Streep took the role of Linda to stay with John Cazale, who
had lung cancer; Robert De Niro had suggested her after seeing her in The Cherry Orchard. Line producer Robert Relyea declined the job, and producer Deeley
</item 1>

<item 2>
The Deer Hunter
I 'd been working 20 hours a day for a month . I got on the plane the next day , and I went back to Manhattan and my carpenter job . '' Deeley 's reaction to
the revised script ( edit ) Deeley felt the revised script , now called The Deer Hunter , broke fresh ground for the project . The protagonist in the Redeker /
Garfinkle script , Merle , was an individual who sustained a bad injury in active service and was damaged psychologically by his violent experiences , but was
nevertheless a tough character with strong nerves and guts . Cimino and Washburn 's revised script distilled the three aspects of Merle 's personality and
separated them out into three distinct characters . They became three old friends who grew up in the same small industrial town and worked in the same steel
mill , and in due course were drafted together to Vietnam . In the original script , the roles of Merle ( later renamed Mike ) and Nick were reversed in the
last half of the film . Nick returns home to Linda , while Mike remains in Vietnam , sends money home to help Steven , and meets his tragic fate at the Russian
roulette table .
</item 2>

<item 3>
The Deer Hunter
( Television Production ) . Chicago , IL : WTTW . ^ Jump up to : The Deer Hunter ( 1978 ) -- Filming locations Jump up ^ `` Lemko Hall '' . The Encyclopedia of
Cleveland History . May 24 , 2002 . Jump up ^ `` 7 Movie Locations in Bangkok - Bangkok.com Magazine '' . Bangkok.com . Retrieved 2016 - 10 - 17 . Jump up ^ Nam
, Suzanne ( 2012 ) . Moon Thailand . Avalon Travel . p. 320 . ISBN 9781598809695 . Jump up ^ Krause , Mariella ( 2013 ) . Lonely Planet Pacific Northwest 's
Best Trips . Lonely Planet . p. 118 . ISBN 1741798159 . Jump up ^ `` The Deer Hunter film locations ( 1978 ) '' . Movie-locations.com . Retrieved 2016 - 10 - 17
. Jump up ^ Randy Fox Writer and photographer ( 2012 - 05 - 05 ) .
</item 3>

<item 4>
The Deer Hunter
Additionally , director Cimino instructed the props department to fashion complete Pennsylvania IDs for each of them , including driver 's licenses , medical
cards , and various other pieces of paraphernalia , in order to enhance each actor 's sense of his character . Pre-production ( edit ) There has been
considerable debate , controversy , and conflicting stories about how The Deer Hunter was initially developed and written . Director and co-writer Michael
Cimino , writer Deric Washburn , and producers Barry Spikings and Michael Deeley all have different versions of how the film came to be . Development ( edit )
In 1968 , the record company EMI formed a new company called EMI Films , headed by producers Barry Spikings and Michael Deeley . Deeley purchased the first
draft of a spec script called The Man Who Came to Play , written by Louis Garfinkle and Quinn K. Redeker , for $19,000 . The spec script was about people who go
to Las Vegas to play Russian roulette . `` The screenplay had struck me as brilliant , '' wrote Deeley , `` but it was n't complete .
</item 4>

<item 5>
The references document *The Deer Hunter*’s filming in Ohio and West Virginia, including Struthers, Bowladrome Lanes, and Weirton, and note Hollywood’s brief
presence in the region’s factory valleys alongside *Reckless*. They also cover production, film locations, critical commentary, the 1979 Academy Awards, editor
Peter Zinner’s Oscar, and related interviews and articles.
</item 5>

<item 6>
The Deer Hunter
During the helicopter stunt , the runners caught on the rope bridge as the helicopter rose , it threatened to seriously injure De Niro and Savage . The actors
gestured and yelled furiously to the crew in the helicopter to warn them . Footage of this is included in the film . According to Cimino , De Niro requested a
live cartridge in the revolver for the scene in which he subjects John Cazale 's character to an impromptu game of Russian roulette , to heighten the intensity
of the situation . Cazale agreed without protest , but obsessively rechecked the gun before each take to make sure that the live round was n't next in the
chamber . While appearing later in the film , the first scenes shot upon arrival in Thailand were the hospital sequences between Walken and the military doctor
. Deeley believed that this scene was `` the spur that would earn him an Academy Award . '' In the final scene in the gambling den between Mike and Nick ,
Cimino had Walken and De Niro improvise in one take .
</item 6>

<item 7>
The Deer Hunter
The Deer Hunter - wikipedia The Deer Hunter Jump to : navigation , search For other uses , see Deer Hunter ( disambiguation ) . The Deer Hunter UK theatrical
release poster Directed by Michael Cimino Produced by Barry Spikings Michael Deeley Michael Cimino John Peverall Screenplay by Deric Washburn Story by Deric
Washburn Michael Cimino Louis Garfinkle Quinn K. Redeker Starring Robert De Niro John Cazale John Savage Meryl Streep Christopher Walken Music by Stanley Myers
Cinematography Vilmos Zsigmond Edited by Peter Zinner Production company EMI Distributed by Universal Pictures Release date December 8 , 1978 ( 1978 - 12 - 08 )
( Los Angeles ) February 23 , 1979 ( 1979 - 02 - 23 ) ( United States ) Running time 183 minutes Country United States Language English Russian Vietnamese
French Budget $15 million Box office $49 million The Deer Hunter is a 1978 American epic war drama film co-written and directed by Michael Cimino about a trio
of Russian American steelworkers whose lives are changed forever after they fight in the Vietnam War .
</item 7>

<item 8>
The Deer Hunter
The Deer Hunter unleashed a new , raw dynamic in combat and action , paving the way for Platoon , Saving Private Ryan and Clint Eastwood 's Iwo Jima films . ''
In a 2011 interview with Rotten Tomatoes , actor William Fichtner retrospectively stated that he and his partner were silenced after seeing the film , stating
that `` the human experience was just so pointed ; their journeys were so difficult , as life is sometimes . I remember after seeing it , walking down the
street -- I actually went with a girl on a date and saw The Deer Hunter , and we left the theater and walked for like an hour and nobody said anything ; we were
just kind of stunned about that . '' The deaths of approximately twenty - five people who died playing Russian roulette were reported as having been influenced
by scenes in the movie . Honors and recognition ( edit ) In 1996 , The Deer Hunter was selected for preservation in the United States National Film Registry by
the Library of Congress as being `` culturally , historically , or aesthetically significant '' .
</item 8>

<item 9>
The Deer Hunter
The reception scene was filmed at nearby Lemko Hall . The amateur extras lined up for the crowded wedding - dance sequences drank real liquor and beer . The
scenes were filmed in the summer , but were set in the fall . To accomplish a look of fall , individual leaves were removed from deciduous trees . Zsigmond also
had to desaturate the colors of the exterior shots , partly in camera and in the laboratory processing . The production manager asked each of the Russian
immigrant extras to bring to the location a gift - wrapped box to double for wedding presents . The manager figured if the extras did this , not only would the
production save time and money , but the gifts would also look more authentic . Once the unit wrapped and the extras disappeared , the crew discovered to their
amusement that the boxes were n't empty but filled with real presents , from china to silverware . `` Who got to keep all these wonderful offerings , '' wrote
Deeley `` is a mystery I never quite fathomed . '' Cimino originally claimed that the wedding scene would take up 21 minutes of screen time . In the end , it
took 51 minutes .
</item 9>

<item 10>
The Deer Hunter
The cast and crew viewed large amounts of news footage from the war to ensure authenticity . The film was shot over a period of six months . The Clairton scenes
comprise footage shot in eight different towns in four states : West Virginia , Pennsylvania , Washington , and Ohio . The initial budget of the film was $8.5
million . Meryl Streep accepted the role of the `` vague , stock girlfriend '' , in order to remain for the duration of filming with John Cazale , who had been
diagnosed with lung cancer . De Niro had spotted Streep in her stage production of The Cherry Orchard and had suggested that she play his girlfriend Linda .
Before the beginning of principal photography , Deeley had a meeting with the film 's appointed line producer Robert Relyea . Deeley hired Relyea after meeting
him on the set of Bullitt ( 1968 ) and was impressed with his experience . However , Relyea declined the job , refusing to disclose his reason why . Deeley
suspected that Relyea sensed in director Cimino something that would have made production difficult .
</item 10>

<item 11>
The Deer Hunter
Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State
Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
Post-production ( edit ) By this point , The Deer Hunter had cost $13 million and the film still had to go through an arduous post-production . Film editor
Peter Zinner was given 600,000 feet of printed film to edit , a monumental task at the time . Producers Spikings and Deeley were pleased with the first cut ,
which ran for three and a half hours . `` We were thrilled by what we saw , '' wrote Deeley , `` and knew that within the three and a half hours we watched
there was a riveting film . '' Executives from Universal , including Lew Wasserman and Sid Sheinberg , were not very enthusiastic . `` I think they were shocked
, '' recalled Spikings . `` What really upset them was ' God Bless America ' .
</item 11>

<item 12>
The Deer Hunter
In the end , it took 51 minutes . Deeley believes that Cimino always planned to make this prologue last for an hour , and `` the plan was to be advanced by
stealth rather than straight dealing . '' At this point in the production , nearly halfway through principal photography , Cimino was already over budget , and
producer Spikings could tell from the script that shooting the extended scene could sink the project . The bar and the steel mill ( edit ) The bar was specially
constructed in an empty storefront in Mingo Junction , Ohio for $25,000 ; it later became an actual saloon for local steel mill workers . U.S. Steel allowed
filming inside its Cleveland mill , including placing the actors around the furnace floor , only after securing a $5 million insurance policy . Other filming
took place in Pittsburgh . Hunting the Deer ( edit ) The first deer to be shot was depicted in a `` gruesome close - up '' , although he was hit with a
tranquilizer dart . The stag that Michael allows to get away later was the same one used on TV commercials for the Connecticut Life Insurance Company .
</item 12>

<item 13>
*The Deer Hunter* filming locations included Cleveland’s Tremont neighborhood: St. Theodosius Russian Orthodox Cathedral and Lemko Hall, used for church and
wedding scenes, plus U.S. Steel’s Central Furnaces for mill scenes. Patpong in Bangkok represented Saigon’s red-light district; Sai Yok, Thailand, and
Washington’s Mount Baker–Snoqualmie National Forest and Nooksack Falls provided other settings, including deer-hunting scenes. Steubenville and Struthers, Ohio
</item 13>

<item 14>
The sources document *The Deer Hunter* (1978)’s production, locations, editing, reception, and legacy. Filming took place in Ohio and West Virginia, Cleveland,
Bangkok and other parts of Thailand, and the Pacific Northwest. Editor Peter Zinner assembled 600,000 feet of footage; his 3½-hour cut was shortened. References
cover the film’s controversial Russian roulette scenes, reviews and scholarship, soundtrack and home-video releases, box office, and 1979 Oscars.
</item 14>

<item 15>
*The Deer Hunter* follows steelworkers Mike Vronsky, Steven Pushkov, and Nick Chevotarevich in Clairton, Pennsylvania, in late 1967, as they prepare for
marriage and military service, supported by friends Stan, Axel, and bar owner John Welsh. The source also outlines the film’s critical and cast responses,
themes, reception, awards, legacy, and home-media history.
</item 15>

<item 16>
The wedding scenes in *The Deer Hunter* were filmed in summer at Lemko Hall but made to look like fall by removing leaves and desaturating exterior colors.
Extras drank real alcohol and brought wrapped wedding gifts; the crew later found the boxes contained genuine presents. Cimino’s planned 21-minute wedding
sequence grew to 51 minutes. Frankie Valli’s “Can’t Take My Eyes Off You” and Orthodox and Russian folk music feature in the film. It opened in New York and Los
</item 16>

<item 17>
The Deer Hunter
His direction to his actors : `` You put the gun to your head , Chris , you shoot , you fall over and Bobby cradles your head . '' Filming locations ( edit )
Lemko Hall St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko
Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces
in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok ,
Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots .
</item 17>

<item 18>
*The Deer Hunter* (1978), directed by Michael Cimino, is an American Vietnam War drama and anti-war film. Set in Pennsylvania and Vietnam across 1967, 1968, and
1975, it was filmed in several U.S. locations, Bangkok, and Thailand. The film won Academy Awards including Best Picture, Best Director, Best Supporting Actor,
and Best Film Editing, and is in the U.S. National Film Registry. A 1980 *Magill
</item 18>

<item 19>
The Deer Hunter
2 Washburn 's claim 3.2. 3 Deeley 's reaction to the revised script 4 Filming 4.1 The wedding scenes 4.2 The bar and the steel mill 4.3 Hunting the deer 4.4
Vietnam and the Russian roulette scenes 4.5 Filming locations 5 Post-production 5.1 Sound design 5.2 Previews 6 Soundtrack 6.1 Selected tracks 7 Release 8
Analysis 8.1 Controversy over Russian roulette 8.1. 1 Critics ' response 8.1.
</item 19>

<item 20>
*The Deer Hunter* stars Robert De Niro, Christopher Walken and John Savage, with John Cazale, Meryl Streep and George Dzundza. Set in working-class Clairton,
Pennsylvania, and Vietnam, it developed from an unproduced Las Vegas screenplay, *The Man Who Came to Play*. Michael Cimino and Deric Washburn adapted its
Russian-roulette premise to the Vietnam War. The troubled production cost $15 million; its Russian-roulette scenes drew
</item 20>
=== END ITEM id=970b1ed5b5f07ae1 ===
