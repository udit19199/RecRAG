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

=== ITEM id=5644c437402fd3ea ===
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
Gamete
: A Guide to Biology W / Prep - U . Macmillan . pp. 237 -- . ISBN 978 - 1 - 4292 - 2318 - 8 . Retrieved 8 October 2010 . ^ Jump up to : Newson , AJ ; Smajdor ,
AC ( 2005 ) . `` Artificial gametes : new paths to parenthood ? '' . Journal of Medical Ethics. 31 : 184 -- 186 . doi : 10.1136 / jme. 2003.004986 . Retrieved
26 February 2015 . ^ Jump up to : Sparrow , Robert ( 4 April 2013 ) . `` In vitro eugenics '' . Journal of Medical Ethics . doi : 10.1136 / medethics - 2012 -
101200 . Retrieved 8 March 2015 .
</item 1>

<item 2>
Human fertilization
Sperm preparation ( edit ) Further information : Acrosome reaction At the beginning of the process , the sperm undergoes a series of changes , as freshly
ejaculated sperm is unable or poorly able to fertilize . The sperm must undergo capacitation in the female 's reproductive tract over several hours , which
increases its motility and destabilizes its membrane , preparing it for the acrosome reaction , the enzymatic penetration of the egg 's tough membrane , the
zona pellucida , which surrounds the oocyte . Zona pellucida ( edit ) After binding to the corona radiata the sperm reaches the zona pellucida , which is an
extra-cellular matrix of glycoproteins . A special complementary molecule on the surface of the sperm head binds to a ZP3 glycoprotein in the zona pellucida .
This binding triggers the acrosome to burst , releasing enzymes that help the sperm get through the zona pellucida . Some sperm cells consume their acrosome
prematurely on the surface of the egg cell , facilitating the penetration by other sperm cells .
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
Human fertilization
Fusion ( edit ) Fertilization and implantation in humans . After the sperm enters the cytoplasm of the oocyte ( also called ovocyte ) , the tail and the outer
coating of the sperm disintegrate and the cortical reaction takes place , preventing other sperm from fertilizing the same egg . The oocyte now undergoes its
second meiotic division producing the haploid ovum and releasing a polar body . The sperm nucleus then fuses with the ovum , enabling fusion of their genetic
material . Cell membranes ( edit ) The fusion of cell membranes of the secondary oocyte and sperm takes place . Transformations ( edit ) In preparation for the
fusion of their genetic material both the oocyte and the sperm undergo transformations as a reaction to the fusion of cell membranes . The oocyte completes its
second meiotic division . This results in a mature ovum . The nucleus of the oocyte is called a pronucleus in this process , to distinguish it from the nuclei
that are the result of fertilization . The sperm 's tail and mitochondria degenerate with the formation of the male pronucleus . This is why all mitochondria in
humans are of maternal origin .
</item 4>

<item 5>
Human fertilization
As a population , sperm cells have on average 50 % genome similarity so the premature acrosomal reactions aid fertilization by a member of the same cohort . It
may be regarded as a mechanism of kin selection . Recent studies have shown that the egg is not passive during this process . Cortical reaction ( edit ) Once
the sperm cells find their way past the zona pellucida , the cortical reaction occurs . Cortical granules inside the secondary oocyte fuse with the plasma
membrane of the cell , causing enzymes inside these granules to be expelled by exocytosis to the zona pellucida . This in turn causes the glyco - proteins in
the zona pellucida to cross-link with each other -- i.e. the enzymes cause the ZP2 to hydrolyse into ZP2f -- making the whole matrix hard and impermeable to
sperm . This prevents fertilization of an egg by more than one sperm . The cortical reaction and acrosome reaction are both essential to ensure that only one
sperm will fertilize an egg . Fusion ( edit ) Fertilization and implantation in humans .
</item 5>

<item 6>
Gamete
In species that produce two morphologically distinct types of gametes , and in which each individual produces only one type , a female is any individual that
produces the larger type of gamete -- called an ovum ( or egg ) -- and a male produces the smaller tadpole - like type -- called a sperm . In short a gamete is
an egg ( female gamete ) or a sperm ( male gamete ) . This is an example of anisogamy or heterogamy , the condition in which females and males produce gametes
of different sizes ( this is the case in humans ; the human ovum has approximately 100,000 times the volume of a single human sperm cell ) . In contrast ,
isogamy is the state of gametes from both sexes being the same size and shape , and given arbitrary designators for mating type . The name gamete was introduced
by the Austrian biologist Gregor Mendel . Gametes carry half the genetic information of an individual , one ploidy of each type , and are created through
meiosis . Oogenesis is the process of female gamete formation in animals .
</item 6>

<item 7>
Gamete
When mature the haploid ovule produces the female gamete which are ready for fertilization . The male haploid is pollen and is produced by the anther , when
pollen lands on a mature stigma of a flower it grows a pollen tube down into the flower . The haploid pollen then produces sperm by mitosis and releases them
for fertilization . Notes and references ( edit ) Jump up ^ `` gamete '' . Online Etymology Dictionary . Jump up ^ Marshall , A.M. 1893 . Vertebrate embryology
: a text - book for students and practitioners . GP Putnam 's Sons . Jump up ^ Yeung , C. , M. Anapolski , M. Depenbusch , M. Zitzmann , and T. Cooper . 2003 .
`` Human sperm volume regulation . Response to physiological changes in osmolality , channel blockers and potential sperm osmolytes . '' Human Reproduction 18 :
1029 . ^ Jump up to : Jay Phelan ( 30 April 2009 ) . What Is Life ? : A Guide to Biology W / Prep - U . Macmillan . pp.
</item 7>

<item 8>
Human fertilization
Human fertilization - wikipedia Human fertilization Jump to : navigation , search Part of a series on Human growth and development Stages Human embryogenesis
Fetus Infant Toddler Early childhood Child Preadolescence Adolescence Adult Middle age Old age Biological milestones Fertilization Childbirth Walking Language
acquisition Puberty Menopause Ageing Death Development and psychology Pre - and perinatal Infant and child Adolescent Youth Young adult Adult Maturity
Developmental stage theories Attachment Ecological Psychosocial Psychosexual development Moral Cognitive Cultural - historical Evolutionary Human body portal
The acrosome reaction for a sea urchin , a similar process . Note that the picture shows several stages of one and the same spermatozoon - only one penetrates
the ovum Illustration depicting ovulation and fertilization . Human fertilization is the union of a human egg and sperm , usually occurring in the ampulla of
the fallopian tube . The result of this union is the production of a zygote cell , or fertilized egg , initiating prenatal development . Scientists discovered
the dynamics of human fertilization in the nineteenth century . The process of fertilization involves a sperm fusing with an ovum .
</item 8>

<item 9>
Human fertilization
Human Reproduction Update. 19 ( 6 ) : 604 -- 624 . doi : 10.1093 / humupd / dmt031 . PMC 3796946 . PMID 23856356 . ^ Jump up to : Marieb , Elaine M. Human
Anatomy and Physiology , 5th ed . pp. 1119 - 1122 ( 2001 ) . ISBN 0 - 8053 - 4989 - 8 Jump up ^
https://www.genderselectionauthority.com/blog/five-facts-about-xx-or-xy Jump up ^ Wagner F , Erdösová B , Kylarová D ( December 2004 ) . `` Degradation phase of
apoptosis during the early stages of human metanephros development '' . Biomed Pap Med Fac Univ Palacky Olomouc Czech Repub. 148 ( 2 ) : 255 -- 6 . doi :
10.5507 / bp. 2004.054 . PMID 15744391 . Jump up ^ Robinson , H.P. ; Fleming , J.E.E. ( 1975 ) .
</item 9>

<item 10>
Gamete
Retrieved 8 March 2015 . ( hide ) Human physiology of sexual reproduction Menstrual cycle Menarche Menstruation Follicular phase Ovulation Luteal phase
Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human
sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination Fertilisation / Fertility Implantation Pregnancy
Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation ( Feminization Virilization ) Puberty (
Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset hypogonadism ) Tanner scale Egg Ovum
Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary -- gonadal axis Hypothalamic -- pituitary --
prolactin axis Andrology Hormone Breast Thelarche Breast development Lactation Breastfeeding Retrieved from `` https://en.
</item 10>

<item 11>
Gamete
Gamete - wikipedia Gamete Jump to : navigation , search Part of a series on Sex Biological terms Sexual dimorphism Sexual differentiation Feminization
Virilization Sex - determination system XY X0 ZW Z0 Temperature - dependent Haplodiploidy Heterogametic sex Homogametic sex Sex chromosome X chromosome Y
chromosome Testis - determining factor Hermaphrodite Sequential hermaphroditism Intersex Sexual reproduction Evolution of sexual reproduction Anisogamy Isogamy
Germ cell Meiosis Gametogenesis Spermatogenesis Oogenesis Gamete spermatozoon ovum Fertilization External fertilization Internal fertilization Sexual selection
Plant reproduction Fungal reproduction Sexual reproduction in animals Sexual intercourse Copulation Human reproduction Sexuality Plant sexuality Animal
sexuality Human sexuality Mechanics Differentiation Activity Sex portal Biology portal A gamete ( from Ancient Greek γαμετή gamete from gamein `` to marry '' )
is a haploid cell that fuses with another haploid cell during fertilization ( conception ) in organisms that sexually reproduce .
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
Oogenesis is the process of female gamete formation in animals . This process involves meiosis ( including meiotic recombination ) occurring in the diploid
primary oocyte to produce the haploid ovum ( gamete ) . Spermatogenesis is the process of male gamete formation in animals . This process also involves meiosis
( including meiotic recombination ) occurring in the diploid primary spermatocyte to produce the haploid spermatozoon ( gamete ) . Contents ( hide ) 1
Dissimilarity 2 Sex determination in humans and birds 3 Artificial gametes 4 Plants 5 Notes and references Dissimilarity ( edit ) In contrast to a gamete , the
diploid somatic cells of an individual contain one copy of the chromosome set from the sperm and one copy of the chromosome set from the egg cell ; that is ,
the cells of the offspring have genes expressing characteristics of both the father and the mother . A gamete 's chromosomes are not exact duplicates of either
of the sets of chromosomes carried in the diploid chromosomes , and often undergo random mutations resulting in modified DNA ( and subsequently , new proteins
and phenotypes ) .
</item 14>

<item 15>
Human fertilization
Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 . Jump up ^ Angier , Natalie ( 2007 - 06 - 12 ) . `` Sleek , Fast and Focused : The Cells That Make Dad
Dad '' . The New York Times . Jump up ^ Suzanne Wymelenberg , Science and Babies , National Academy Press , page 17 Jump up ^ Richard E. Jones and Kristin H.
Lopez , Human Reproductive Biology , Third Edition , Elsevier , 2006 , page 238 Jump up ^ `` Fertilization : The Cortical Reaction '' . Boundless . Boundless .
Retrieved 14 March 2013 . Jump up ^ Jodar , M. ; Selvaraju , S. ; Sendler , E. ; Diamond , M.P. ; Krawetz , S.A. ; for the Reproductive Medicine Networks ( 2013
) . `` The presence , role and clinical use of spermatozoal RNAs '' . Human Reproduction Update. 19 ( 6 ) : 604 -- 624 .
</item 15>

<item 16>
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 16>

<item 17>
Human fertilization
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 17>

<item 18>
Human fertilization
doi : 10.1016 / j. jpeds. 2004.07. 010 . External links ( edit ) Fertilization ( Conception ) ( hide ) Human physiology of sexual reproduction Menstrual cycle
Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium
oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination
Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation
( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset
hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary --
gonadal axis Hypothalamic
</item 18>

<item 19>
Human fertilization
In a reference group representing all women , the 95 % prediction interval of the LMP - to - ovulation is 8.2 to 20.5 days . The average time to birth has been
estimated to be 268 days ( 38 weeks and two days ) from ovulation , with a standard deviation of 10 days or coefficient of variation of 3.7 % . Fertilization
age is sometimes used postnatally ( after birth ) as well to estimate various risk factors . For example , it is a better predictor than postnatal age for risk
of intraventricular hemorrhage in premature babies treated with extracorporeal membrane oxygenation . Diseases ( edit ) Various disorders can arise from defects
in the fertilization process . Polyspermy results from multiple sperm fertilizing an egg . However , some researchers have found that in rare pairs of fraternal
twins , their origin might have been from the fertilization of one egg cell from the mother and eight sperm cells from the father . This possibility has been
investigated by computer simulations of the fertilization process .
</item 19>

<item 20>
Superfecundation
Superfecundation - wikipedia Superfecundation Jump to : navigation , search This article needs additional citations for verification . Please help improve this
article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2009 ) ( Learn how and when to remove this template
message ) Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to
twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal
superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two
separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning ,
genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through
artificial insemination .
</item 20>
=== END ITEM id=5644c437402fd3ea ===

=== ITEM id=b580afb39f95b88e ===
Gold sentences and facts:
Sentence 0: `` Where Have All the Flowers Gone ? '' is a modern folk - style song . The melody and the first three verses were written by Pete Seeger in 1955 and published in Sing Out ! magazine . Additional verses were added in May 1960 by Joe Hickerson , who turned it into a circular song . Its rhetorical `` where ? '' and meditation on death place the song in the ubi sunt tradition . In 2010 , the New Statesman listed it as one of the `` Top 20 Political Songs '' .
  Fact 0.0: Where Have All the Flowers Gone? is a modern folk-style song.
  Fact 0.1: The melody of Where Have All the Flowers Gone? was written by Pete Seeger in 1955.
  Fact 0.2: The first three verses of Where Have All the Flowers Gone? were written by Pete Seeger in 1955.
  Fact 0.3: The melody of Where Have All the Flowers Gone? was published in Sing Out! magazine.
  Fact 0.4: The first three verses of Where Have All the Flowers Gone? were published in Sing Out! magazine.
  Fact 0.5: Additional verses of Where Have All the Flowers Gone? were added in May 1960 by Joe Hickerson.
  Fact 0.6: Joe Hickerson turned Where Have All the Flowers Gone? into a circular song.
  Fact 0.7: The rhetorical 'where?' and meditation on death of Where Have All the Flowers Gone? place the song in the ubi sunt tradition.
  Fact 0.8: In 2010, the New Statesman listed Where Have All the Flowers Gone? as one of the 'Top 20 Political Songs'.

Retrieved items:
<item 1>
Where Have All the Flowers Gone?
Croatian folk band Zlatni Dukati performed a version of the song entitled `` Iznad polja makova '' ( `` Above the fields of poppy '' ) during the Croatian War
of Independence . A piano version of the song by Scottish pop singer and songwriter Jimmy Sommerville appears on his 2009 album Suddenly Last Summer . Kirsten
Hasberg , of Kassel Germany , recorded a parody entitled Sag , die Energiewende , wo ist sie geblieben ? about the German transition to renewable energies and
`` energy democracy . '' Erzsi Kovács , Hungarian pop singer recorded a version in Hungarian Classical guitarist Sharon Isbin recorded an instrumental version
in her 2009 album Journey to the New World . British Folk - Rock group The Tansads included a version on their 1995 live album Drag Down The Moon . German Avant
- garde group Einstürzende Neubauten recorded a German version of the song for their 2014 album Lament . Lara Veronin , Russian - Taiwanese - American singer
recorded a version for the 2012 Taiwanese drama Alice in Wonder City .
</item 1>

<item 2>
Where Have All the Flowers Gone?
Version Title Artist Basque Loreak non dira ? Lou Topet , Harkaitz Cano Belarusian Дзе кветкі ўсе ? Bar Akaryna Bengali কোথায় গেল তারা ? ( Kothay Gelo Tara )
Kabir Suman Catalan Què se n'ha fet d'aquelles flors ? Roslyn Smith , La Marta ( Club Super3 ) Chinese 花 兒 怎麼 不見 了 ? Poon Sow Keng ( 潘秀瓊 ) Croatian Kamo je
cvijeće otišlo ? Monia Verardi Czech Řekni , kde ty kytky jsou Judita Čeřovská , Marie Rottrová , Marta Kubišová Danish Where Have All the Flowers Gone Savage
Rose Dutch Zeg me waar de bloemen zijn Jaap Fischer English Where have all the flowers gone ?
</item 2>

<item 3>
Where Have All the Flowers Gone?
The 1964 release of the song as a Columbia Records 45 single , 13 - 33088 , by Pete Seeger was inducted into the Grammy Hall of Fame in 2002 in the Folk
category . Contents ( hide ) 1 Composition 2 Versions 3 Grammy Hall of Fame 4 See also 5 References 6 Bibliography Composition ( edit ) Seeger found inspiration
for the song in October 1955 while he was on a plane bound for a concert at Oberlin College , one of the few venues which would hire him during the McCarthy era
. Leafing through his notebook he saw the passage , `` Where are the flowers , the girls have plucked them . Where are the girls , they 've all taken husbands .
Where are the men , they 're all in the army . '' These lines were taken from the traditional Cossack folk song `` Koloda - Duda '' , referenced in the Mikhail
Sholokhov novel And Quiet Flows the Don ( 1934 ) , which Seeger had read `` at least a year or two before '' . Seeger created a song which was subsequently
published in Sing Out in 1962 .
</item 3>

<item 4>
Where Have All the Flowers Gone?
Johnny Rivers had a 1965 top 40 hit in the US with a folk rock version , reaching # 26 on the Billboard Hot 100 and # 9 in Canada . Grady Martin released an
instrumental version in 1965 on his Instrumentally Yours album . Harry Belafonte has made one recording of it at a benefit concert in Stockholm , Sweden , 1966
on the album BEL - 1 . Lester Flatt and Earl Scruggs included the song on their 1968 album Changin ' Times . Walter Jackson recorded a R & B version in Chicago
for Okeh records in 1967 . Jazz guitarist Wes Montgomery recorded an instrumental version in his trademark style on the 1968 LP Road Song In 1969 , Rufus Harley
recorded a jazz instrumental version on his trademark bagpipes , but the track was never commercially released until it was included in his posthumously
released limited edition collection Courage - The Atlantic Recordings in 2006 . The Landsmen released the song as a 45 single on Arvee . Bill Anderson recorded
the song on his eponymous 1971 album .
</item 4>

<item 5>
Where Have All the Flowers Gone?
Oğuz Tarihmen Ukrainian Де всі квіти , розкажи De vsi kvity , rozkazhy Maria Burmaka Ukrainian Квіти де ? Kvity De ? Yana Zavarzina Grammy Hall of Fame ( edit )
Pete Seeger 's recording of his composition was inducted into the Grammy Hall of Fame , which is a special Grammy award established in 1973 to honor recordings
that are at least 25 years old and that have `` qualitative or historical significance . '' Pete Seeger : Grammy Hall of Fame Awards Year recorded Title Genre
Label Year inducted 1964 `` Where Have All the Flowers Gone ? '' Folk ( single ) Columbia 2002 See also ( edit ) List of anti-war songs References ( edit ) Jump
up ^ Seeger , Pete . `` Where Have All the Flowers Gone '' . Sing Out ! . 11 ( 5 ) . Jump up ^ Hickerson , Joe ( 2009 -- 2010 ) . `` The Songfinder '' . Sing
Out ! . 53 ( 2 ) : 76 .
</item 5>

<item 6>
Where Have All the Flowers Gone?
Sing Out ! . 53 ( 2 ) : 76 . ^ Jump up to : Joe Hickerson . `` Where Have All the Flowers Gone ? '' . presentation to SEM ( Society for Ethnomusicology ) , 50th
Annual Meeting in Atlanta ( quoted in thread ) . Mudcat.org . Retrieved October 20 , 2009 . ^ Jump up to : Smith , Ian K ( March 25 , 2010 ) . `` Top 20
Political Songs : Where Have All the Flowers Gone '' . New Statesman . Retrieved March 25 , 2010 . Jump up ^ A Folk Legend 's Fertile Ground , Oberlin Alumni
Magazine , summer 2014 Jump up ^ Notes from : Where Have All the Flowers Gone - The Songs of Pete Seeger ^ Jump up to : Dunaway , David King ( 2008 ) . How Can
I Keep From Singing ? The Ballad of Pete Seeger , pp. 228 - 30 . Random House , Inc . ISBN 0 - 345 - 50608 - 1 .
</item 6>

<item 7>
Where Have All the Flowers Gone?
Versions ( edit ) The Kingston Trio recorded the song in 1961 . Believing it to be a traditional song , they claimed authorship , although upon notice from
Seeger they had their name removed and credited Seeger and Hickerson . Seeger acknowledged their success with this song . Their single , with `` O Ken Karanga
'' as the A-side and the hit `` Where Have All The Flowers Gone ? '' the B - side , reached # 21 in the 1962 Billboard Hot 100 chart and # 4 on the Easy
Listening chart . Peter , Paul and Mary included the song on their eponymous debut album ( which spent five weeks as the # 1 album in the country ) in 1962 .
Marlene Dietrich performed the song in English , French , and German . The song was first performed in French ( as `` Qui peut dire où vont les fleurs ? '' ) by
Marlene in 1962 at a UNICEF concert . She also recorded the song in English and in German , the latter titled `` Sag ' mir , wo die Blumen sind '' , with lyrics
translated by Max Colpet .
</item 7>

<item 8>
Where Have All the Flowers Gone?
Bethlehem , Pennsylvania : Sing Out ! . pp. 166 -- 169 . ISBN 978 - 1 - 881322 - 01 - 6 . OCLC 28150656 . Pete Seeger Studio albums American Folk Songs for
Children God Bless the Grass Dangerous Songs ! ? Rainbow Race At 89 Pete Remembers Woody Live albums We Shall Overcome Songs `` The Bells of Rhymney '' `` God
's Counting on Me , God 's Counting on You '' `` Gotta Travel On '' `` If I Had a Hammer '' `` If You Miss Me at the Back of the Bus '' `` Little Boxes '' `` My
Rainbow Race '' `` Pittsburgh Town '' `` Turn ! Turn ! Turn ! '' `` Waist Deep in the Big Muddy `` We Shall Overcome '' `` Where Have All the Flowers Gone ? ''
Almanac Singers Songs for John Doe Talking Union Deep Sea Chanteys and Whaling Ballads Sod Buster Ballads Songs of the Lincoln Battalion Dear Mr. President The
Weavers The Weavers at Carnegie Hall The Weavers at Carnegie Hall Vol.
</item 8>

<item 9>
Where Have All the Flowers Gone?
Elly Vilhjálms & Ragnar Bjarnason Irish Cá bhfuil siad uainn , scoth na mbláth ? Feargal Ó Béarra Italian Dove andranno i nostri fiori ? Patty Pravo Japanese
Hana wa doko e itta ? Kiyoshiro Imawano Polish Gdzie są kwiaty z tamtych lat ? Sława Przybylska Portuguese Para onde foram todas as flores Jarmila Ferreira
Martins Romanian Unde au dispărut toate florile Alexandru Constantinescu Russian Где цветы , дай мне ответ ? Gde cvety , day mne otvet ? Oleg Nesterov , Masha
Makarova Russian Ты скажи мне , где цветы Zhanna Bichevskaya Slovenian Kam so šle vse rožice Tomaž Domicelj Spanish ¿ Dónde están las flores ? Rolando Alarcón
Swedish Inga blommor finns det mer Lars Lönndahl Turkish Söyle Çiçekler nerde ?
</item 9>

<item 10>
Where Have All the Flowers Gone?
Seeger created a song which was subsequently published in Sing Out in 1962 . He recorded a version with three verses on The Rainbow Quest album ( Folkways LP FA
2454 ) released in July 1960 . Later , Joe Hickerson added two more verses with a recapitulation of the first in May 1960 in Bloomington , Indiana . In 2010 ,
the New Statesman listed it as one of the `` Top 20 Political Songs '' . The song appeared on the compilation album Pete Seeger 's Greatest Hits ( 1967 )
released by Columbia Records as CS 9416 . Pete Seeger 's recording from the Columbia album The Bitter and the Sweet ( November 1962 ) , CL 1916 , produced by
John H. Hammond was also released as a Columbia Hall of Fame 45 single as 13 - 33088 backed by `` Little Boxes '' in August , 1965 . Versions ( edit ) The
Kingston Trio recorded the song in 1961 .
</item 10>

<item 11>
Where Have All the Flowers Gone?
Paul and Mary songs Hidden categories : All articles lacking reliable references Articles lacking reliable references from December 2012 All articles with
unsourced statements Articles with unsourced statements from December 2008 Interlanguage link template link number Pages using citations with format and no URL
Wikipedia articles with VIAF identifiers Talk Contents About Wikipedia Brezhoneg Čeština Deutsch Esperanto فارسی Français Galego Italiano Latina Lëtzebuergesch
日本 語 Polski Português Русский Suomi Svenska Tiếng Việt 粵語 中文 10 more Edit links This page was last edited on 16 April 2018 , at 18 : 24 . Text is available
under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy
. Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 11>

<item 12>
Where Have All the Flowers Gone?
Chris de Burgh has recorded a new version which is featured on his 2008 album Footsteps . The song was sung at the funeral of Harry Patch , the last British
soldier of the First World War , in Wells Cathedral on August 9 , 2009 . The Folkswingers recorded an instrumental version of the song for their second album 12
String Guitar ! Vol. 2 . A Polish - language version was sung by Sława Przybylska ( Polish title : `` Gdzie są kwiaty z tamtych lat ? '' ) A Czech - language
version of the song ( `` Řekni , kde ty kytky jsou '' ) was also created and recorded by several popular artists , such as Judita Čeřovská ( cz ) , Marie
Rottrová ( cz ) , or Marta Kubišová . Čeřovská 's version was one of the OST songs of Czech film Rebelové .
</item 12>

<item 13>
Where Have All the Flowers Gone?
Where Have All the Flowers Gone ? - Wikipedia Where Have All the Flowers Gone ? Jump to : navigation , search For the 2008 documentary , see Where Have All the
Flowers Gone ? ( film ) . 1960 release on The Rainbow Quest LP , Folkways , FA 2454 , by Pete Seeger Columbia Hall of Fame 45 rpm single release as 13 - 33088
featuring the November 1962 version . August 1965 . `` Where Have All The Flowers Gone ? '' Song Language English Composer ( s ) Pete Seeger Lyricist ( s ) Pete
Seeger and Joe Hickerson `` Where Have All the Flowers Gone ? '' is a modern folk - style song . The melody and the first three verses were written by Pete
Seeger in 1955 and published in Sing Out ! magazine . Additional verses were added in May 1960 by Joe Hickerson , who turned it into a circular song . Its
rhetorical `` where ? '' and meditation on death place the song in the ubi sunt tradition . In 2010 , the New Statesman listed it as one of the `` Top 20
Political Songs '' .
</item 13>

<item 14>
Where Have All the Flowers Gone?
Bill Anderson recorded the song on his eponymous 1971 album . American R&B band Earth , Wind & Fire covered the song on the 1972 album Last Days and Time .
Richie Havens recorded the song in 1972 . Yellow Magic Orchestra recorded the song in 1980 and released it in the 1999 compilation album `` YMO GO HOME ! ''
Hannes Wader recorded a German version as the final track for his 1982 album Daß nichts bleibt wie es war . City recorded a German version in their 1983 album
Unter der Haut . Bernie Sanders covered the song on his 1987 album We Shall Overcome . A Russian version of the song was created in 1998 by Oleg Nesterov , a
lead singer of Megapolis , and later performed in duet with Masha Makarova ( Masha I Medvedi ) in a music video . Olivia Newton - John recorded the song on her
2004 album Indigo : Women of Song . Country singer Dolly Parton has also recorded a rendition of the song , on her 2005 album Those Were the Days .
</item 14>

<item 15>
Where Have All the Flowers Gone?
Record Research . p. 137 . Jump up ^ `` Marlene Dietrich , Actor / Singer '' . Answers.com . Retrieved 7 April 2010 . Jump up ^ `` Marlene Dietrich - Sag mir wo
die Blumen sind '' . Offiziellecharts.de . Retrieved 27 June 2016 . Jump up ^ Album title En kväll med Towa och Lasse , track 8 , record label Teldec , Hamburg
, cataloged in the Swedish Media Database ( SMDb ) of the Royal Library in Stockholm . Jump up ^ Inga blommor finns det mer , blog post by Enn Kokk , without
date , read January 20 , 2014 . Jump up ^ Grady Martin . Instrumentally Yours . AllMusic.com . Jump up ^ Grammy Hall of Fame Database . Bibliography ( edit )
Seeger , Pete ; Blood , Peter ( 1993 ) . Where have all the flowers gone : a singer 's stories , songs , seeds , robberies ( book ) format = requires url = (
help ) ( Biography ) . Bethlehem , Pennsylvania : Sing Out !
</item 15>

<item 16>
Where Have All the Flowers Gone?
Roy Orbison recorded a version of the song which appears on the album The Connoisseur 's Orbison . Eddy Arnold and The Needmore Creek Singers recorded the song
on October 9 , 1963 , and released it on the Folk Song Book album released in January 1964 . Vera Lynn recorded the song as the eleventh cut on her 1964 album
`` Among My Souvenirs '' . The Brothers Four recorded the song on their 1964 LP `` More Big Folk Hits '' , Columbia Records , CL - 2213 . The Four Seasons
recorded the song on their 1964 Philips album Born to Wander , PHM 200 129 . Lars Lönndahl recorded the song in 1964 with Swedish lyrics Inga blommor finns det
mer , translated in 1962 by Beppe Wolgers . Joan Baez included the German version ( Sagt Mir wo die Blumen sind ) on her 1965 album Farewell Angelina .
</item 16>

<item 17>
Where Have All the Flowers Gone?
Pete Seeger , The Kingston Trio , Peter , Paul and Mary , Johnny Rivers , many others Esperanto Ĉiuj floroj estas for Duo Espera Estonian Kuhu küll kõik lilled
jäid Lindpriid Finnish Minne kukat kadonneet Kukonpojat French Qui peut dire où vont les fleurs ? Eva ( de ) , Marlene Dietrich , Francis Lemarque , Dalida
German Sag mir , wo die Blumen sind Marlene Dietrich , Hannes Wader , Juliane Werding , Nana Mouskouri , Joan Baez , Lolita ( Austrian singer ) , Hildegard Knef
, Einstürzende Neubauten Hebrew איפה הפרחים כולם Eifo Haprachim Kulam שלישיית גשר הירקון ( Gesher Hayarkon Trio ) Hungarian Hova tűnt a sok virág ? Mária Mezei
, Péter Gerendás Icelandic Hvert er farið blómið blátt ?
</item 17>

<item 18>
Where Have All the Flowers Gone?
She performed the German version on a tour of Israel , where she was warmly received ; she was the first person to break the taboo of using German publicly in
Israel since WWII . Her version peaked # 32 in German charts . Dalida also recorded the song in French as `` Que sont devenues les fleurs ? '' , adapted by Guy
Béart in 1962 ( Les Années Barclay , vol. 5 , 1962 ) . Jaap Fischer recorded the song in Dutch as `` Zeg me waar de bloemen zijn '' ( single , B side of `` Jan
Soldaat '' , 1963 ) . Conny van den Bos recorded the song in Dutch `` Waar zijn al die bloemen toch ? '' , released 1963 . The Searchers released their version
on the album Meet The Searchers , released June 1963 . The Springfields featuring Dusty Springfield released a version in German in 1963 . Bobby Darin recorded
the song on the Golden Folk Hits album on Capitol , 2007 , which was released in November 1963 .
</item 18>

<item 19>
Where Have All the Flowers Gone?
Berlin ( 1965 ) Live albums Live at the Café de Paris ( 1954 ) Dietrich in Rio ( 1959 ) Wiedersehen mit Marlene ( 1960 ) Dietrich in London ( 1965 ) Selected
singles `` Falling in Love Again '' `` The Boys in the Backroom '' `` Lili Marlene '' `` Sag ' mir , wo die Blumen sind '' `` Die Antwort Weiss Ganz Allein Der
Wind '' `` Come Rain or Come Shine '' Videos An Evening with Marlene Dietrich ( 2003 ) Related articles Discography Filmography Marlene VIAF : 185891514
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Where_Have_All_the_Flowers_Gone%3F&oldid=836764381 '' Categories : American folk songs Anti-war
songs 1955 songs 1962 singles Pete Seeger songs 1965 singles Johnny Rivers songs The Searchers ( band ) songs The Kingston Trio songs Songs written by Pete
Seeger Peter ,
</item 19>

<item 20>
Where Have All the Flowers Gone?
ISBN 0 - 345 - 50608 - 1 . Jump up ^ Pete Seeger - Little Boxes / Where Have All the Flowers Gone . Discogs.com . Jump up ^ Pete Seeger - The Bitter and the
Sweet . Discogs.com . Jump up ^ Where Have All the Flowers Gone ? Second Hand Songs . Jump up ^ The Kingston Trio time line . The single was released on
December 18 , 1961 by the group on Capitol Records as a 45 single , 4671 . Source : Liner notes for The Kingston Trio : The Capital Years ( Capitol Records
CD7243 8 28498 2 7 ) . Jump up ^ Gilliland , John ( 1969 ) . `` Show 18 - Blowin ' in the Wind : Pop discovers folk music . ( Part 1 ) '' ( audio ) . Pop
Chronicles . University of North Texas Libraries . Track 5 . Jump up ^ Whitburn , Joel ( 2002 ) . Top Adult Contemporary : 1961 - 2001 . Record Research . p.
137 .
</item 20>
=== END ITEM id=b580afb39f95b88e ===

=== ITEM id=6032d7debb80563d ===
Gold sentences and facts:
Sentence 0:  At the 2002 Commonwealth Games she won a silver medal with Sara Petersen in the women's doubles, and a bronze medal in the mixed team.
  Fact 0.0: She won a silver medal at the 2002 Commonwealth Games.
  Fact 0.1: She won the silver medal with Sara Petersen in the women's doubles at the 2002 Commonwealth Games.
  Fact 0.2: She won a bronze medal in the mixed team at the 2002 Commonwealth Games.
Sentence 1: The 2002 Commonwealth Games, officially known as the XVII Commonwealth Games and commonly known as Manchester 2002 were held in Manchester, England, from 25 July to 4 August 2002.
  Fact 1.0: The 2002 Commonwealth Games were officially known as the XVII Commonwealth Games.
  Fact 1.1: The 2002 Commonwealth Games were commonly known as Manchester 2002.
  Fact 1.2: The 2002 Commonwealth Games were held in Manchester, England.
  Fact 1.3: The 2002 Commonwealth Games were held from 25 July to 4 August 2002.

Retrieved items:
<item 1>
2005 Challenge Bell – Doubles
Carly Gullickson and María Emilia Salerni were the defending champions, but Gullickson decided not to participate this year.

 Salerni partnered with Marion Bartoli, but withdrew from their semifinal match against Līga Dekmeijere and Ashley Harkleroad.
</item 1>

<item 2>
Nicole Gordon (badminton)
Nicole Gordon (born 17 March 1976 in Lower Hutt, New Zealand) is a female badminton player from New Zealand.

 At the 2002 Commonwealth Games she won a silver medal with Sara Petersen in the women's doubles, and a bronze medal in the mixed team.
</item 2>

<item 3>
1999 Copa Colsanitas – Doubles
The 1999 Copa Colsanitas – Doubles was the doubles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Janette Husárová and Paola Suárez were the defending champions but only Suárez competed that year with Laura Montalvo.
</item 3>

<item 4>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 4>

<item 5>
Marion O'Brien
Marion O'Brien is an Australian Paralympic table tennis player and athlete.

 At the 1964 Tokyo Games, she won a gold medal in the women's doubles C event with Daphne Ceeney, a silver medal in the women's javelin C event, and a bronze
medal in the women's singles C event.

 At the 1968 Tel Aviv Games, she won a silver medal in the women's doubles C event with Elaine Schreiber, and a bronze medal in the women's slalom C event.
</item 5>

<item 6>
2007 Kremlin Cup – Women's Doubles
Květa Peschke and Francesca Schiavone were the defending champions, but Schiavone chose not to participate, and only Peschke competed that year.
</item 6>

<item 7>
Noelle Bassi
Noelle Bassi (married name: Noelle Bassi Smith; born December 1, 1983) is a butterfly swimmer from the United States, who won the silver medal in the women's
200m butterfly event at the 2003 Pan American Games.

 She is best known for her 2004 National Champion title in the 200m butterfly, and her placement on the top 25 world/top 10 U.S. rankings lists for six
consecutive years.

 Bassi is a three-time Olympic Trial Qualifier (2000, 2004, 2008), and a 2004 Olympic Trial Finalist for the U.S. team.
</item 7>

<item 8>
1990 Stockholm Open – Doubles
Jorge Lozano and Todd Witsken were the defending champions, but lost in the quarterfinals this year.
</item 8>

<item 9>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 9>

<item 10>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 10>

<item 11>
2014 Rogers Cup – Women's Doubles
Jelena Janković and Katarina Srebotnik were the defending champions, but they chose not to compete together.

 Janković played alongside Klára Koukalová, but lost in the second round to Michaëlla Krajicek and Barbora Záhlavová-Strýcová.

 Srebotnik teamed up with Květa Peschke, but lost in the second round to Chan Hao-ching and Chan Yung-jan.

<br>
</item 11>

<item 12>
Nicolas N’Godrela won three tennis golds at the 2015 Pacific Games. Aerobic gymnast Remus Nicolai earned 11 world and European medals, then coached in Romania.
Brett McClure won Olympic team silver and is USA Gymnastics’ men’s High Performance Director. Masayoshi Yamamoto won 2014 Asian Games pommel horse gold. Louis
Smith won five Olympic medals across three Games and a 2015 European pommel horse title. Luke
</item 12>

<item 13>
Nicole Strausak
Nicole Strausak (born October 21, 1971) is a Swiss curler who retired from competitive curling in March 2005.

 Amongst other awards, she received a World Junior Silver medal in 1991, a European Silver medal in 1993 and a World Silver medal in 2000.

 In 1999, at the European Curling Championships in Chamonix, as well as receiving a Bronze medal, she was awarded the Fair Play & Friendly Award by her fellow
athletes for her conduct and attitude, on and off the ice.
</item 13>

<item 14>
2010 US Open – Mixed Doubles
Carly Gullickson and Travis Parrott were the defending champions, but lost in the first round to Gisela Dulko and Pablo Cuevas 2–6, 4–6.
</item 14>

<item 15>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 15>

<item 16>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 16>

<item 17>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 17>

<item 18>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 18>

<item 19>
1983 Donnay Indoor Championships – Doubles
Pavel Složil and Sherwood Stewart were the defending champions, but Složil did not participate this year.

 Stewart partnered Ferdi Taygan, losing in the first round.
</item 19>

<item 20>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 20>
=== END ITEM id=6032d7debb80563d ===
