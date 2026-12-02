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

=== ITEM id=18a95ed664dcf1f7 ===
Gold sentences and facts:
Sentence 0: In the 12th century , luxury increased and bedsteads were made of wood much decorated with inlaid , carved , and painted ornamentation . They also used folding beds , which served as couches by day and had cushions covered with silk laid upon leather . At night a linen sheet was spread and pillows placed , while silk - covered skins served as coverlets . The Carolingian manuscripts show metal bedsteads much higher at the head than at the feet , and this shape continued in use until the 13th century in France , many cushions being added to raise the body to a sloping position . In 12th - century manuscripts , the bedsteads appear much richer , with inlays , carving , and painting , and with embroidered coverlets and mattresses in harmony . Curtains were hung above the bed and a small hanging lamp is often shown .
  Fact 0.0: In the 12th century, luxury increased.
  Fact 0.1: In the 12th century, bedsteads were made of wood.
  Fact 0.2: The wooden bedsteads were much decorated with inlaid, carved, and painted ornamentation.
  Fact 0.3: Folding beds were used.
  Fact 0.4: The folding beds served as couches by day.
  Fact 0.5: The folding beds had cushions covered with silk laid upon leather.
  Fact 0.6: At night a linen sheet was spread on the bed.
  Fact 0.7: At night pillows were placed on the bed.
  Fact 0.8: At night silk-covered skins served as coverlets.
  Fact 0.9: Carolingian manuscripts show metal bedsteads much higher at the head than at the feet.
  Fact 0.10: The shape of the metal bedsteads with a higher head continued in use until the 13th century in France.
  Fact 0.11: Many cushions were added to raise the body to a sloping position.
  Fact 0.12: In 12th-century manuscripts, bedsteads appear much richer.
  Fact 0.13: The richer 12th-century bedsteads have inlays, carving, and painting.
  Fact 0.14: The richer 12th-century bedsteads have embroidered coverlets and mattresses in harmony.
  Fact 0.15: Curtains were hung above the bed.
  Fact 0.16: A small hanging lamp is often shown.

Retrieved items:
<item 1>
The excerpt describes bed varieties and historical examples, including an 18th-century Polish-style bed, an 1885 cabinet-bed patent, a mourning bed, and
Chinese-style beds. It explains adjustable beds, common in hospitals and sometimes used at home; dual-adjustable models let partners choose different positions.
The text also includes a notice requesting reliable citations, a list of references, and links to related Wikimedia resources.
</item 1>

<item 2>
Bed
Bed - wikipedia Bed This is the latest accepted revision , reviewed on 10 January 2018 . Jump to : navigation , search For other uses , see Bed ( disambiguation
) . Bedroom on the Detmold Open - air Museum premises A bed is a piece of furniture which is used as a place to sleep or relax . Most modern beds consist of a
soft , cushioned mattress on a bed frame , the mattress resting either on a solid base , often wood slats , or a sprung base . Many beds include a box spring
inner - sprung base , which is a large mattress - sized box containing wood and springs that provide additional support and suspension for the mattress . Beds
are available in many sizes , ranging from infant - sized bassinets and cribs , to small beds for a single person or adult , to large queen and king - size beds
designed for two people . While most beds are single mattresses on a fixed frame , there are other varieties , such as the murphy bed , which folds into a wall
, the sofa bed , which folds out of a sofa , and the bunk bed , which provides two mattresses on two tiers .
</item 2>

<item 3>
Bed
Jump up ^ `` TCTerms - Standard - double vs. Standard - twin ( English ) '' . www.translatorscafe.com . Retrieved 2017 - 10 - 31 . Jump up ^ `` Even Beds Go
King - Size '' Popular Mechanics , December 1954 , p. 128 , bottom of page . Jump up ^ `` The Golden Bed '' . Victoria and Albert Museum . Retrieved 26 May 2013
. Jump up ^ Independent . `` India 's royal riches : The maharajas ' opulent lifestyle '' . Retrieved 31 July 2017 . Jump up ^ Brooklyn Museum . `` Decorative
Arts : Convertible Bed in Form of Upright Piano '' . Retrieved 11 March 2012 . Jump up ^ ( in English ) `` Bed ( Lit à la Polonaise ) '' . getty.edu . Archived
from the original on 1 March 2009 . Retrieved 26 January 2009 . Jump up ^ `` Captain 's bed '' . Dictionary.com . Retrieved 26 May 2012 .
</item 3>

<item 4>
Bed
During the 17th century this curious custom became general , perhaps to avoid the tiresome details of etiquette . Portable beds were used in high society in
France till the end of the Ancien Régime . The earliest of which mention has been found belonged to Charles the Bold . They had curtains over a light framework
, and were in their way as fine as the stationary beds . Iron beds appear in the 18th century ; the advertisements declare them as free from the insects which
sometimes infested wooden bedsteads . Elsewhere , there was also the closed bed with sliding or folding shutters , and in England -- where beds were commonly
quite simple in form -- the four poster was the usual citizen 's bed until the middle of the 19th century . Bed sizes Main article : Bed size Bed sizes vary
considerably around the world , with most countries having their own standards and terminology . While the `` double '' size appears to be standard among
English speaking countries , based on the imperial measurement of 4 ft 6 in by 6 ft 3 in ( 137 cm x 190 cm ) , the sizes for other bed types tend to vary .
</item 4>

<item 5>
Bed
Southampton Medieval Merchant 's House bedroom In the 12th century , luxury increased and bedsteads were made of wood much decorated with inlaid , carved , and
painted ornamentation . They also used folding beds , which served as couches by day and had cushions covered with silk laid upon leather . At night a linen
sheet was spread and pillows placed , while silk - covered skins served as coverlets . The Carolingian manuscripts show metal bedsteads much higher at the head
than at the feet , and this shape continued in use until the 13th century in France , many cushions being added to raise the body to a sloping position . In
12th - century manuscripts , the bedsteads appear much richer , with inlays , carving , and painting , and with embroidered coverlets and mattresses in harmony
. Curtains were hung above the bed and a small hanging lamp is often shown . In the 14th century the woodwork became of less importance , generally being
entirely covered by hangings of rich materials . Silk , velvet , and even cloth of gold were frequently used .
</item 5>

<item 6>
Bed
The mattresses were often filled with pea - shucks , straw , or feathers . At this time great personages were in the habit of carrying most of their property
about with them , including beds and bed - hangings , and for this reason the bedsteads were for the most part mere frameworks to be covered up ; but about the
beginning of the 16th century bedsteads were made lighter and more decorative , since the lords remained in the same place for longer periods . Renaissance and
modern Europe In the 17th century , which has been called `` the century of magnificent beds '' , the style a la duchesse , with tester and curtains only at the
head , replaced the more enclosed beds in France , though they lasted much longer in England . Louis XIV had an enormous number of sumptuous beds , as many as
413 being described in the inventories of his palaces . Some of them had embroideries enriched with pearls , and figures on a silver or golden ground . The
great bed at Versailles had crimson velvet curtains on which `` The Triumph of Venus '' was embroidered . So much gold was used that the velvet scarcely showed
.
</item 6>

<item 7>
Beds range from cribs and standard sizes to bunk, loft, Murphy, trundle, sofa, futon, hospital, adjustable, water, and storage designs. Frames—typically wood or
metal—support mattresses with rails, slats, or springs; bedding includes pillows and blankets. U.S. mattress sizes span cot to king, with California king longer
and narrower than standard king. Bed history runs from natural floor bedding and ancient raised beds to increasingly luxurious medieval and early-modern
designs, including
</item 7>

<item 8>
Bed
A futon is a traditional style of Japanese bed using a mattress on a wooden frame . Futons are also available in a larger Western style which can fold halfway
for sitting . Futons were traditionally made with cotton , but in the 2000s , many futons include synthetic foam . A four poster bed is a bed with four posts ,
one in each corner , that support a tester . A hammock is a piece of suspended fabric or netting , used on ships and in some homes . A hideaway bed , invented
by Sarah E. Goode in response to the needs of apartment - dwellers , folds up into another piece of furniture , such as a shelf or desk , when not in use . A
hospital bed is specifically designed to facilitate convalescence , traditionally in a hospital or nursing facility , but increasingly in other settings , such
as a private residence . Hospital beds are typically adjustable , so that the head or feet can be raised or lowered . Modern hospital beds commonly have wheels
to assist in moderate relocation , but they are larger and generally more permanently placed than a trolley ( US : gurney ) .
</item 8>

<item 9>
Bed
Ancient Romans had various kinds of beds for repose . These included : lectus cubicularis , or chamber bed , for normal sleeping lectus genialis , the marriage
bed , it was much decorated , and was placed in the atrium opposite the door lectus discubitorius , or table bed , on which they ate -- for they ate while lying
on their left sides -- there usually being three people to one bed , with the middle place accounted the most honorable position lectus lucubratorius , for
studying and a lectus funebris , or emortualis , on which the dead were carried to the pyre Medieval Europe The ancient Germans lay on the floor on beds of
leaves covered with skins , or in a kind of shallow chest filled with leaves and moss . In the early Middle Ages they laid carpets on the floor or on a bench
against the wall , placed upon them mattresses stuffed with feathers , wool , or hair , and used skins as a covering . Curtains were hung from the ceiling or
from an iron arm projecting from the wall . They appear to have generally lain naked in bed , wrapping themselves in large linen sheets which were stretched
over the cushions .
</item 9>

<item 10>
From the 12th century, beds grew more luxurious, with carved, painted or inlaid frames, silk coverings, embroidered linens, curtains and lamps. Mattresses used
straw, pea-shucks or feathers; portable beds were often simple frameworks. By the 14th century, rich hangings overshadowed the woodwork, while 16th-century beds
became lighter and more decorative. The 17th century prized magnificent beds, including Louis XIV’s lavish examples. In the 18
</item 10>

<item 11>
Bed
Silk , velvet , and even cloth of gold were frequently used . Inventories from the beginning of the 14th century give details of these hangings lined with fur
and richly embroidered . It was then that the Four poster bed ( also known as a tester bed ) made its first appearance , the bed being slung from the ceiling or
fastened to the walls , a form which developed later into a room within a room , shut in by double curtains , sometimes even to exclude all drafts . The space
between bed and wall was called the ruelle , and very intimate friends were received there . The 14th century is also the time when feather beds became highly
prized possessions . In the 15th century beds became very large , reaching 7 to 8 feet ( 2.1 to 2.4 m ) by 6 to 7 feet ( 1.8 to 2.1 m ) . The mattresses were
often filled with pea - shucks , straw , or feathers .
</item 11>

<item 12>
In the 14th century, beds were adorned with silk, velvet, fur, and embroidery; ceiling- or wall-supported four-poster beds evolved into curtained
rooms-within-rooms. The space beside the bed, the ruelle, hosted intimate visitors, and feather mattresses became prized. By the 15th century, beds reached
roughly 7–8 by 6–7 feet, with straw, pea-shuck, or feather fillings. Notable examples include the Great Bed of
</item 12>

<item 13>
Bed
So much gold was used that the velvet scarcely showed . Napoleon I 's bed In the 18th century feather pillows were first used as coverings in Germany , which in
the fashions of the bed and the curious etiquette connected with the bedchamber followed France for the most part . The beds were a la duchesse , but in France
itself there was great variety both of name and shape . The custom of the `` bed of justice '' upon which the king of France reclined when he was present in
parliament , the princes being seated , the great officials standing , and the lesser officials kneeling , was held to denote the royal power even more than the
throne . Louis XI is credited with its first use and the custom lasted till the end of the monarchy . In the chambre de parade , where the ceremonial bed was
placed , certain persons , such as ambassadors or great lords , whom it was desired to honour , were received in a more intimate fashion than the crowd of
courtiers . At Versailles women received their friends in their beds , both before and after childbirth , during periods of mourning , and even directly after
marriage -- in fact in any circumstances which were thought deserving of congratulation or condolence .
</item 13>

<item 14>
Bed
Most often , the difference is 2 - 5 inches . Notable examples The Great Bed of Ware , one of the largest beds in the world One of the largest beds in the world
is the Great Bed of Ware , made in about 1580 . It is 3.26 metres ( 10.7 ft ) wide , 3.38 metres ( 11.1 ft ) long . The bed is mentioned by Shakespeare in
Twelfth Night . It is now in the Victoria and Albert Museum ( V&A ) in London . Another bed in the V&A is the Golden Bed created by William Burges in 1879 . In
1882 , an Indian Maharajah had a bed made of solid silver . At each corner of the bed there was a life - sized statue of a naked woman holding a fan . When the
Maharajah lay on the bed , his weight started a mechanism that made the women wave their fans . In 1865 , a convertible bed in the form of an upright piano was
available , which could provide home entertainment while saving space . Types This section does not cite any sources . Please help improve this section by
adding citations to reliable sources .
</item 14>

<item 15>
Bed
Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( April 2015 ) ( Learn how and
when to remove this template message ) See also : Category : Beds Lit à la Polonaise ( Polish style bed ) , Royal Castle in Warsaw , 18th century . Patent #
322,177 , on 14 July 1885 issued to Sarah E. Goode for a cabinet bed Drawing of a candle - lit mourning bed ( Trauergerüst ) for abbess Franziska Christine von
Pfalz - Sulzbach , 1776 Chinese style beds There are many varieties of beds : An adjustable bed is a bed that can be adjusted to a number of different positions
. Most hospital beds are adjustable , so that a patient can have different parts of her body elevated for medical reasons . Some people have adjustable beds in
private homes . Some adjustable beds are designed for couples ; they use two separate mattresses and adjustment mechanisms . This permits one partner to be
lying flat to sleep while the other has the head and shoulders elevated to watch television or read .
</item 15>

<item 16>
Portable beds became common in 17th-century France, likely simplifying etiquette, and remained fashionable until the Ancien Régime ended. Charles the Bold owned
the earliest recorded example; such beds had curtains on light frames and could be as elaborate as fixed beds. Iron beds appeared in the 18th century,
advertised as insect-resistant. Other designs included shuttered beds; four-posters were common in England until the mid-19th century. Bed sizes vary worldwide;
the English-speaking “double
</item 16>

<item 17>
Bed
Roman mattresses were stuffed with reeds , hay , or wool . Feathers were used towards the end of the Republic , when custom demanded luxury . Small cushions
were placed at the head and sometimes at the back . The bedsteads were high and could only be ascended by the help of steps . They were often arranged for two
people , and had a board or railing at the back , as well as the raised portion at the head . The counterpanes were sometimes very costly , generally purple
embroidered with figures in gold ; and rich hangings fell to the ground masking the front . The bedsteads themselves were often of bronze inlaid with silver ,
and Elagabalus had one of solid silver . In the walls of some houses at Pompeii bed niches are found which were probably closed by curtains or sliding
partitions . Ancient Romans had various kinds of beds for repose .
</item 17>

<item 18>
Bed
Contents ( hide ) 1 History 1.1 Ancient world 1.2 Medieval Europe 1.3 Renaissance and modern Europe 2 Bed sizes 3 Notable examples 4 Types 5 Frames 6 See also 7
References 8 External links History Ancient world Tutankhamun 's gilded bed from the 14th century BC Early beds were little more than piles of straw or some
other natural material ( e.g. a heap of palm leaves , animal skins , or dried bracken ) . An important change was raising them off the ground , to avoid drafts
, dirt , and pests . Bedding dated around to 3600 BC was discovered in Sibudu Cave , South Africa . The bedding consists of sedge and other monocotyledons
topped with the leaves of Cryptocarya woodii Engl . Beds found in a preserved northern Scottish village , which were raised boxes made of stone and likely
topped with comfortable fillers , were dated to between 3200 BC and 2200 BC . The Egyptians had high bedsteads which were ascended by steps , with bolsters or
pillows , and curtains to hang around .
</item 18>

<item 19>
Roman beds used mattresses stuffed with reeds, hay, or wool; feathers appeared later as luxury became fashionable. Small cushions supported the head and
sometimes back. High bedsteads, often for two, had steps, raised headboards, and rear rails. Wealthy owners used costly purple, gold-embroidered counterpanes
and floor-length hangings; frames could be bronze inlaid with silver, or even solid silver. Pompeian homes also had bed niches, possibly screened by curtains
</item 19>

<item 20>
Early beds were piles of straw, leaves, skins, or other natural materials; raising them off the ground helped avoid drafts, dirt, and pests. Bedding from about
3600 BC was found in South Africa, and raised stone beds from 3200–2200 BC in Scotland. Egyptians used elevated beds with steps, pillows, and curtains. Romans
had distinct beds for sleeping, marriage, dining, studying, and carrying the dead. Medieval Europeans used floor bedding or benches with mattresses stuffed with
</item 20>
=== END ITEM id=18a95ed664dcf1f7 ===

=== ITEM id=d6b040a4f15a16c4 ===
Gold sentences and facts:
Sentence 0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning , genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through artificial insemination .
  Fact 0.0: Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse.
  Fact 0.1: Superfecundation can lead to twin babies from two separate biological fathers.
  Fact 0.2: The term superfecundation is derived from fecund.
  Fact 0.3: Fecund means the ability to produce offspring.
  Fact 0.4: Heteropaternal superfecundation refers to the fertilization of two separate ova by two different fathers.
  Fact 0.5: Homopaternal superfecundation refers to the fertilization of two separate ova from the same father.
  Fact 0.6: Homopaternal superfecundation leads to fraternal twins.
  Fact 0.7: Heteropaternal superfecundation is referred to as a form of atypical twinning.
  Fact 0.8: Genetically, the twins from heteropaternal superfecundation are half siblings.
  Fact 0.9: Superfecundation is rare.
  Fact 0.10: Superfecundation can occur through separate occurrences of sexual intercourse.
  Fact 0.11: Superfecundation can occur through artificial insemination.

Retrieved items:
<item 1>
Superfecundation
PMID 26548710 . Jump up ^ Wenk , R.E. ; Houtz , T ; Brooks , M ; Chiafari , F.A. ( 1992 ) . `` How frequent is heteropaternal superfecundation ? '' . Acta
geneticae medicae et gemellologiae. 41 ( 1 ) : 43 -- 7 . PMID 1488855 .
</item 1>

<item 2>
Superfecundation
Fertility and Sterility. 76 ( 3 ) : 621 -- 3 . doi : 10.1016 / S0015 - 0282 ( 01 ) 01976 - 8 . PMID 11532493 . Jump up ^ Susan Scutti ( November 3 , 2017 ) . ``
Surrogate mom delivers two babies , one her own '' . CNN . Further reading ( edit ) `` Doctors Discover Dallas Twins Have Two Different Dads '' , Fox News , Sky
News , 2009 Lu , H.L. ; Wang , C.X. ; Wu , F.Q. ; Li , J.J. ( 1994 ) . `` Paternity identification in twins with different fathers '' . Journal of forensic
sciences . 39 ( 4 ) : 1100 -- 2 . PMID 8064269 .
</item 2>

<item 3>
Human fertilization
doi : 10.1016 / j. jpeds. 2004.07. 010 . External links ( edit ) Fertilization ( Conception ) ( hide ) Human physiology of sexual reproduction Menstrual cycle
Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid sperm ) Oogenesis ( oogonium
oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection Orgasm Ejaculation Insemination
Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation
( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset
hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary Reproductive endocrinology and infertility Hypothalamic -- pituitary --
gonadal axis Hypothalamic
</item 3>

<item 4>
Superfecundation
Time . Retrieved March 23 , 2017 . Jump up ^ `` Public Education Pamphlets '' . sogc.org . ^ Jump up to : Ambach , E ; Parson , W ; Brezinka , C ( 2000 ) . ``
Superfecundation and dual paternity in a twin pregnancy ending with placental abruption '' . Journal of forensic sciences . 45 ( 1 ) : 181 -- 3 . PMID 10641935
. ^ Jump up to : McNamara , Helen C. ; Kane , Stefan C. ; Craig , Jeffrey M. ; Short , Roger V. ; Umstad , Mark P. ( 2016 ) . `` A review of the mechanisms and
evidence for typical and atypical twinning '' . American Journal of Obstetrics and Gynecology. 214 ( 2 ) : 172 -- 91 . doi : 10.1016 / j. ajog. 2015.10. 930 .
PMID 26548710 . Jump up ^ Wenk , R.E.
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
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 6>

<item 7>
Superfecundation
PMID 8064269 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Superfecundation&oldid=818981440 '' Categories : Reproduction Twin Triplets Multiple
births Free sex Sibling Hidden categories : Articles needing more detailed references All articles with dead external links Articles with dead external links
from June 2017 Articles needing additional references from May 2009 All articles needing additional references Talk Contents About Wikipedia Deutsch فارسی
Français Nederlands Polski Português Русский Slovenčina Edit links This page was last edited on 6 January 2018 , at 18 : 28 . About Wikipedia
</item 7>

<item 8>
Human fertilization
Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 . Jump up ^ Angier , Natalie ( 2007 - 06 - 12 ) . `` Sleek , Fast and Focused : The Cells That Make Dad
Dad '' . The New York Times . Jump up ^ Suzanne Wymelenberg , Science and Babies , National Academy Press , page 17 Jump up ^ Richard E. Jones and Kristin H.
Lopez , Human Reproductive Biology , Third Edition , Elsevier , 2006 , page 238 Jump up ^ `` Fertilization : The Cortical Reaction '' . Boundless . Boundless .
Retrieved 14 March 2013 . Jump up ^ Jodar , M. ; Selvaraju , S. ; Sendler , E. ; Diamond , M.P. ; Krawetz , S.A. ; for the Reproductive Medicine Networks ( 2013
) . `` The presence , role and clinical use of spermatozoal RNAs '' . Human Reproduction Update. 19 ( 6 ) : 604 -- 624 .
</item 8>

<item 9>
Two Treatises of Government
According to Filmer , the Biblical Adam in his role as father possessed unlimited power over his children and this authority passed down through the generations
. Locke attacks this on several grounds . Accepting that fatherhood grants authority , he argues , it would do so only by the act of begetting , and so can not
be transmitted to one 's children because only God can create life . Nor is the power of a father over his children absolute , as Filmer would have it ; Locke
points to the joint power parents share over their children outlined in the Bible . In the Second Treatise Locke returns to a discussion of parental power . (
Both of these discussions have drawn the interest of modern feminists such as Carole Pateman . ) Filmer also suggested that Adam 's absolute authority came from
his ownership over all the world . To this , Locke rebuts that the world was originally held in common ( a theme that will return in the Second Treatise ) . But
, even if it were not , he argues , God 's grant to Adam covered only the land and brute animals , not human beings .
</item 9>

<item 10>
Superfecundation
Superfecundation - wikipedia Superfecundation Jump to : navigation , search This article needs additional citations for verification . Please help improve this
article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2009 ) ( Learn how and when to remove this template
message ) Superfecundation is the fertilization of two or more ova from the same cycle by sperm from separate acts of sexual intercourse , which can lead to
twin babies from two separate biological fathers . The term superfecundation is derived from fecund , meaning the ability to produce offspring . Heteropaternal
superfecundation refers to the fertilization of two separate ova by two different fathers . Homopaternal superfecundation refers to the fertilization of two
separate ova from the same father , leading to fraternal twins . While heteropaternal superfecundation is referred to as a form of atypical twinning ,
genetically , the twins are half siblings . Superfecundation , while rare , can occur through either separate occurrences of sexual intercourse or through
artificial insemination .
</item 10>

<item 11>
Gamete
Sex determination in humans and birds ( edit ) In humans , a normal ovum can carry only an X chromosome ( of the X and Y chromosomes ) , whereas a sperm may
carry either an X or a Y ( a non-normal ovum can end up carrying two or no X chromosomes , as a result of a irregularity at either of the two stages of meiosis
, while a non-normal sperm cell can end up carrying either no sex - defining chromosomes , an XY pair , or XX pair as a result of the forementioned reason ) ;
ergo the male sperm can play a role in determining the sex of any resulting zygote , if the zygote has two X chromosomes it may develop into a female , if it
has an X and a Y chromosome , it may develop into a male . For birds , the female ovum determines the sex of the offspring , through the ZW sex - determination
system . Artificial gametes ( edit ) Artificial gametes , also known as In vitro derived gametes ( IVD ) , stem cell - derived gametes ( SCDGs ) , and In vitro
generated gametes ( IVG ) , are gametes derived from stem cells .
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
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 13>

<item 14>
Gamete
Research shows that artificial gametes may be a reproductive technique for same - sex male couples , although a surrogate mother would still be required for the
gestation period . Women who have passed menopause may be able to produce eggs and bear genetically related children with artificial gametes . Robert Sparrow
wrote , in the Journal of Medical Ethics , that embryos derived from artificial gametes could be used to derive new gametes and this process could be repeated
to create multiple human generations in the laboratory . This technique could be used to create cell lines for medical applications and for studying the
heredity of genetic disorders . Additionally , this technique could be used for human enhancement by selectively breeding for a desired genome or by using
recombinant DNA technology to create enhancements that have not arisen in nature . Plants ( edit ) Plants which reproduce sexually also have gametes . However ,
since plants have an alternation of diploid and haploid generations some differences exist . In flowering plants the flowers use meiosis to produce a haploid
generation which produce gametes through mitosis . The female haploid is called the ovule and is produced by the ovary of the flower .
</item 14>

<item 15>
Superfecundation
PMID 1488855 . Jump up ^ Fierro , Pamela Prindle ( January 5 , 2016 ) , `` Heteropaternal Superfecundation - Twins with Different Fathers '' , About.com ,
archived from the original on April 4 , 2016 Jump up ^
https://www.scopus.com/record/display.uri?eid=2-s2.0-0020008620&origin=inward&txGid=F6227767DB3CDB724EA92EFC60A5A985.wsnAw8kcdt7IPYLO0V48gA%3a2 Jump up ^
Amsalem , Hagai ; Tsvieli , Rimona ; Zentner , Bat Sheva ; Yagel , Simcha ; Mitrani - Rosenbaum , Stella ; Hurwitz , Arye ( 2001 ) . `` Monopaternal
superfecundation of quintuplets after transfer of two embryos in an in vitro fertilization cycle '' . Fertility and Sterility. 76 ( 3 ) : 621 -- 3 .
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
Superfecundation
This is known as superfetation . Heteropaternal superfecundation in mammals ( edit ) Heteropaternal superfecundation is common in animals such as cats and dogs
. Stray dogs can produce litters in which every puppy has a different sire . Though rare in humans , cases have been documented . In one study on humans , the
frequency was 2.4 % among dizygotic twins whose parents had been involved in paternity suits . Cases involving superfecundation ( edit ) Koen and Teun Stuart ,
Dutch boys who were the result of in vitro fertilization ( IVF ) . In a mixup at the laboratory , equipment had been used twice , causing another man 's sperm
to be mixed with the intended father 's . In 1995 , a young woman gave birth to diamniotic monochorionic twins , who were originally assumed to be monozygotic
twins until a paternity suit led to a DNA test . This led to the discovery that the twins had different fathers .
</item 17>

<item 18>
Superfecundation
Contents ( hide ) 1 Conception 2 Heteropaternal superfecundation in mammals 3 Cases involving superfecundation 4 See also 5 References 6 Further reading
Conception ( edit ) Superfecundation most commonly happens within hours or days of the first instance of fertilization with ova released during the same cycle .
The time window when eggs are able to be fertilized is small . Sperm cells can live inside a female 's body for four to five days . Once ovulation occurs , the
egg remains viable for 12 -- 48 hours before it begins to disintegrate . Thus , the fertile period can span five to seven days . Ovulation is usually suspended
during pregnancy to prevent further ova becoming fertilized and to help increase the chances of a full - term pregnancy . However , if an ovum is released after
the female was already impregnated when previously ovulating , a chance of a second pregnancy occurs , albeit at a different stage of development . This is
known as superfetation .
</item 18>

<item 19>
Human fertilization
The process of fertilization involves a sperm fusing with an ovum . The most common sequence begins with ejaculation during copulation , follows with ovulation
, and finishes with fertilization . Various exceptions to this sequence are possible , including artificial insemination , in vitro fertilization , external
ejaculation without copulation , or copulation shortly after ovulation . Upon encountering the secondary oocyte , the acrosome of the sperm produces enzymes
which allow it to burrow through the outer jelly coat of the egg . The sperm plasma then fuses with the egg 's plasma membrane , the sperm head disconnects from
its flagellum and the egg travels down the Fallopian tube to reach the uterus . In vitro fertilization ( IVF ) is a process by which egg cells are fertilized by
sperm outside the womb , in vitro . Contents ( hide ) 1 Anatomy 1.1 Corona radiata 1.2 Cone of attraction and perivitelline membrane 1.3 Sperm preparation 1.4
Zona pellucida 1.4.
</item 19>

<item 20>
Superfecundation
This led to the discovery that the twins had different fathers . In 1982 , twins who were born with two different skin colors were discovered to be conceived as
a result of heteropaternal superfecundation . In 2001 , a case of spontaneous monopaternal superfecundation was reported after a woman undergoing IVF treatments
gave birth to quintuplets after only two embryos were implanted . Genetic testing supported that the twinning was not a result of the embryos splitting , and
that all five boys shared the same father . In 2016 , an IVF - implanted surrogate mother gave birth to two children : one genetically unrelated child from an
implanted embryo , and a biological child from her own egg and her husband 's sperm . See also ( edit ) Castor and Pollux , said to be twins having different
fathers Chimera ( genetics ) Mixed twins Polyspermy References ( edit ) Jump up ^ Worland , Justin ( May 8 , 2015 ) . `` The Science of How Women Can Have Twins
With 2 Different Fathers '' . Time . Retrieved March 23 , 2017 .
</item 20>
=== END ITEM id=d6b040a4f15a16c4 ===

=== ITEM id=f13e2efe9b16d11f ===
Gold sentences and facts:
Sentence 0: An elevator with a counterbalance approximates an ideal Atwood machine and thereby relieves the driving motor from the load of holding the elevator cab -- it has to overcome only weight difference and inertia of the two masses . The same principle is used for funicular railways with two connected railway cars on inclined tracks , and for the elevators on the Eiffel Tower which counterbalance each other . Ski lifts are another example , where the gondolas move on a closed ( continuous ) pulley system up and down the mountain . The ski lift is similar to the counter-weighted elevator , but with a constraining force provided by the cable in the vertical dimension thereby achieving work in both the horizontal and vertical dimensions . Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine .
  Fact 0.0: An elevator with a counterbalance approximates an ideal Atwood machine.
  Fact 0.1: A counterbalanced elevator relieves the driving motor from the load of holding the elevator cab.
  Fact 0.2: A counterbalanced elevator's driving motor has to overcome only the weight difference and inertia of the two masses.
  Fact 0.3: The same principle is used for funicular railways with two connected railway cars on inclined tracks.
  Fact 0.4: The same principle is used for the elevators on the Eiffel Tower, which counterbalance each other.
  Fact 0.5: Ski lifts are another example.
  Fact 0.6: In ski lifts, the gondolas move on a closed (continuous) pulley system up and down the mountain.
  Fact 0.7: A ski lift is similar to the counter-weighted elevator, but with a constraining force provided by the cable in the vertical dimension.
  Fact 0.8: A ski lift achieves work in both the horizontal and vertical dimensions.
  Fact 0.9: Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine.

Retrieved items:
<item 1>
Atwood machine
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 1>

<item 2>
Atwood machine
) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 1 = m 1 g ( 2 m 2 + I r 2 ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 1 ) = ( (
m_ ( 1 ) g ( 2m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment
nearest m : T 2 = m 2 g ( 2 m 1 + I r 2 ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 2 ) = ( ( m_ ( 2 ) g ( 2m_ ( 1 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) \ over (
m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \
</item 2>

<item 3>
Atwood machine
a = g m 1 − m 2 m 1 + m 2 ( \ displaystyle a = g ( m_ ( 1 ) - m_ ( 2 ) \ over m_ ( 1 ) + m_ ( 2 ) ) ) For example , substituting into m 1 a = m 1 g − T ( \
displaystyle m_ ( 1 ) a = m_ ( 1 ) g-T ) , results in T = 2 g m 1 m 2 m 1 + m 2 = 2 g 1 / m 1 + 1 / m 2 ( \ displaystyle T = ( 2gm_ ( 1 ) m_ ( 2 ) \ over m_ ( 1
) + m_ ( 2 ) ) = ( 2g \ over 1 / m_ ( 1 ) + 1 / m_ ( 2 ) ) ) Equations for a pulley with inertia and friction ( edit ) For very small mass differences between m
and m , the rotational inertia I of the pulley of radius r can not be neglected .
</item 3>

<item 4>
Transformer types
However , they cost more to make , as winding requires more complex and slower equipment . They can be mounted by a bolt through the center , using washers and
rubber pads or by potting in resin . Autotransformer ( edit ) Main article : Autotransformer An autotransformer has one winding that is tapped at some point
along the winding . Voltage is applied across a portion of the winding , and a higher ( or lower ) voltage is produced across another portion of the same
winding . The equivalent power rating of the autotransfomer is lower than the actual load power rating . It is calculated by : load VA × ( Vin -- Vout ) / Vin .
For example , an auto transformer that adapts a 1000 VA load rated at 120 Volts to a 240 Volt supply has an equivalent rating of at least : 1,000 VA × ( 240V --
120V ) / 240V = 500VA . However , the actual rating ( shown on the tally plate ) must be at least 1000 VA .
</item 4>

<item 5>
Transformer types
They are available in power ratings ranging from mW to MW . The insulated laminations minimizes eddy current losses in the iron core . Small appliance and
electronic transformers may use a split bobbin , giving a high level of insulation between the windings . The rectangular cores are made up of stampings , often
in E-I shape pairs , but other shapes are sometimes used . Shields between primary and secondary may be fitted to reduce EMI ( electromagnetic interference ) ,
or a screen winding is occasionally used . Small appliance and electronics transformers may have a thermal cut - out built into the winding , to shut - off
power at high temperatures to prevent further overheating . Toroidal ( edit ) Toroidal transformer Doughnut shaped toroidal transformers save space compared to
E-I cores , and may reduce external magnetic field . These use a ring shaped core , copper windings wrapped round this ring ( and thus threaded through the ring
during winding ) , and tape for insulation . Toroidal transformers have a lower external magnetic field compared to rectangular transformers , and can be
smaller for a given power rating . However , they cost more to make , as winding requires more complex and slower equipment .
</item 5>

<item 6>
Atwood machine
ISBN 81 - 85015 - 53 - 8 . Section 1 - 6 , example 2 Jump up ^ See Wikipedia article : https://en.wikipedia.org/wiki/Boat_lift External links ( edit ) Professor
Greenslade 's account on the Atwood Machine Atwood 's Machine by Enrique Zeleny , The Wolfram Demonstrations Project . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Atwood_machine&oldid=792136529 '' Categories : Mechanics Physics experiments Talk Contents About Wikipedia Català
Deutsch Español Français 한국어 Hrvatski Italiano Nederlands 日本 語 Polski Português Русский Srpskohrvatski / српскохрватски Türkçe Українська 中文 Edit links This
page was last edited on 24 July 2017 , at 17 : 58 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy .
</item 6>

<item 7>
Earth's magnetic field
The average magnetic field in the Earth 's outer core was calculated to be 25 gausses , 50 times stronger than the field at the surface . Numerical models (
edit ) Simulating the geodynamo requires numerically solving a set of nonlinear partial differential equations for the magnetohydrodynamics ( MHD ) of the Earth
's interior . Simulation of the MHD equations is performed on a 3D grid of points and the fineness of the grid , which in part determines the realism of the
solutions , is limited mainly by computer power . For decades , theorists were confined to creating kinematic dynamo computer models in which the fluid motion
is chosen in advance and the effect on the magnetic field calculated . Kinematic dynamo theory was mainly a matter of trying different flow geometries and
testing whether such geometries could sustain a dynamo . The first self - consistent dynamo models , ones that determine both the fluid motions and the magnetic
field , were developed by two groups in 1995 , one in Japan and one in the United States . The latter received attention because it successfully reproduced some
of the characteristics of the Earth 's field , including geomagnetic reversals .
</item 7>

<item 8>
Atwood machine
( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Practical implementations ( edit ) Atwood 's original illustrations show the main pulley 's axle
resting on the rims of another four wheels , to minimize friction forces from the bearings . Many historical implementations of the machine follow this design .
An elevator with a counterbalance approximates an ideal Atwood machine and thereby relieves the driving motor from the load of holding the elevator cab -- it
has to overcome only weight difference and inertia of the two masses . The same principle is used for funicular railways with two connected railway cars on
inclined tracks , and for the elevators on the Eiffel Tower which counterbalance each other . Ski lifts are another example , where the gondolas move on a
closed ( continuous ) pulley system up and down the mountain . The ski lift is similar to the counter-weighted elevator , but with a constraining force provided
by the cable in the vertical dimension thereby achieving work in both the horizontal and vertical dimensions . Boat lifts are another type of counter-weighted
elevator system approximating an Atwood machine .
</item 8>

<item 9>
Atwood machine
and our concluding formula for acceleration a = g m 1 − m 2 m 1 + m 2 ( \ displaystyle a = g ( m_ ( 1 ) - m_ ( 2 ) \ over m_ ( 1 ) + m_ ( 2 ) ) ) Conversely ,
the acceleration due to gravity , g , can be found by timing the movement of the weights , and calculating a value for the uniform acceleration a : a = 2 d t 2
( \ displaystyle a = ( \ frac ( 2d ) ( t ^ ( 2 ) ) ) ) . The Atwood machine is sometimes used to illustrate the Lagrangian method of deriving equations of
motion . Equation for tension ( edit ) It can be useful to know an equation for the tension in the string . To evaluate tension , substitute the equation for
acceleration in either of the 2 force equations .
</item 9>

<item 10>
Atwood machine
+ τ f r i c t i o n r g ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 2 ) = ( ( m_ ( 2 ) g ( 2m_ ( 1 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) + ( ( \ tau _ ( \ mathrm (
friction ) ) ) \ over ( rg ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Should bearing friction be negligible ( but not the
inertia of the pulley and not the traction of the string on the pulley rim ) , these equations simplify as the following results : Acceleration : a = g ( m 1 −
m 2 ) m 1 + m 2 + I r 2 ( \ displaystyle a = ( ( g ( m_ ( 1 ) - m_ ( 2 ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) )
</item 10>

<item 11>
Atwood machine
Weight of m 1 ( \ displaystyle m_ ( 1 ) ) and m 2 ( \ displaystyle m_ ( 2 ) ) is simply W 1 = m 1 g ( \ displaystyle W_ ( 1 ) = m_ ( 1 ) g ) and W 2 = m 2 g ( \
displaystyle W_ ( 2 ) = m_ ( 2 ) g ) respectively . Forces affecting m : m 1 g − T = m 1 a ( \ displaystyle \ ; m_ ( 1 ) g-T = m_ ( 1 ) a ) Forces affecting m :
T − m 2 g = m 2 a ( \ displaystyle \ ; T - m_ ( 2 ) g = m_ ( 2 ) a ) and adding the two previous equations we obtain m 1 g − m 2 g = m 1 a + m 2 a ( \
displaystyle \ ; m_ ( 1 ) g - m_ ( 2 ) g = m_ ( 1 ) a + m_ ( 2 ) a ) ,
</item 11>

<item 12>
Atwood machine
Boat lifts are another type of counter-weighted elevator system approximating an Atwood machine . See also ( edit ) Wikimedia Commons has media related to
Atwood 's machine . Frictionless plane Kater 's pendulum Spherical cow Swinging Atwood 's machine Notes ( edit ) Jump up ^ Tipler , Paul A. ( 1991 ) . Physics
For Scientists and Engineers ( 3rd , extended ed . ) . New York : Worth Publishers . p. 160 . ISBN 0 - 87901 - 432 - 6 . Chapter 6 , example 6 - 13 Jump up ^
Goldstein , Herbert ( 1980 ) . Classical Mechanics ( 2nd ed . ) . New Delhi : Addison - Wesley / Narosa Indian Student Edition . pp. 26 -- 27 . ISBN 81 - 85015
- 53 - 8 .
</item 12>

<item 13>
Atwood machine
The angular acceleration of the pulley is given by the no - slip condition : α = a r , ( \ displaystyle \ alpha = ( a \ over r ) , ) where α ( \ displaystyle \
alpha ) is the angular acceleration . The net torque is then : τ n e t = ( T 1 − T 2 ) r − τ f r i c t i o n = I α ( \ displaystyle \ tau _ ( \ mathrm ( net ) )
= \ left ( T_ ( 1 ) - T_ ( 2 ) \ right ) r - \ tau _ ( \ mathrm ( friction ) ) = I \ alpha ) Combining with Newton 's second law for the hanging masses , and
solving for T , T , and a , we get : Acceleration : a = g ( m 1 − m 2 ) − τ f r i c t i o n r m 1 + m 2 + I r 2 ( \ displaystyle a = ( ( g ( m_ ( 1 ) - m_ ( 2 )
) - ( \ tau _ ( \ mathrm ( friction ) ) \ over r ) ) \ over ( m_ (
</item 13>

<item 14>
Some transformer windings require slower, more complex equipment to manufacture; units may be center-bolted with washers and rubber pads or potted in resin. An
autotransformer uses one tapped winding, with input and output voltages taken from different portions. Its equivalent rating is load VA × (Vin − Vout)/Vin,
though its actual rating must cover the full load. For ratios up to about 3:1, it is typically cheaper, lighter, smaller, and more efficient
</item 14>

<item 15>
Atwood machine
_ ( \ mathrm ( friction ) ) \ over r ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 1 = m 1 g (
2 m 2 + I r 2 + τ f r i c t i o n r g ) m 1 + m 2 + I r 2 ( \ displaystyle T_ ( 1 ) = ( ( m_ ( 1 ) g ( 2m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) + ( ( \ tau _
( \ mathrm ( friction ) ) ) \ over ( rg ) ) ) ) \ over ( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Tension in string segment nearest m : T 2 =
m 2 g ( 2 m 1 + I r 2 + τ f r i c t i o n r g ) m 1 + m 2
</item 15>

<item 16>
Transformer types
Unsourced material may be challenged and removed . ( January 2013 ) ( Learn how and when to remove this template message ) Transactor ( edit ) A transactor is a
combination of a transformer and a reactor . A transactor has an iron core with an air - gap , which limits the coupling between windings . Hedgehog ( edit )
Hedgehog transformers are occasionally encountered in homemade 1920s radios . They are homemade audio interstage coupling transformers . Enamelled copper wire
is wound round the central half of the length of a bundle of insulated iron wire ( e.g. , florists ' wire ) , to make the windings . The ends of the iron wires
are then bent around the electrical winding to complete the magnetic circuit , and the whole is wrapped with tape or string to hold it together . Variometer and
variocoupler ( edit ) Variometer used in 1920s radio receiver A variometer is a type of continuously variable air - core RF inductor with two windings .
</item 16>

<item 17>
The Atwood machine, invented by George Atwood in 1784, demonstrates classical mechanics using two masses connected by a string over a pulley. For an ideal,
massless pulley and string, acceleration is \(a=g(m_1-m_2)/(m_1+m_2)\), and tension is \(T=2gm_1m_2/(m_1+m_2)\); equal masses remain in neutral equilibrium.
Pulley inertia and friction reduce acceleration and create different
</item 17>

<item 18>
Atwood machine
Atwood machine - wikipedia Atwood machine Jump to : navigation , search Illustration of Atwood machine , 1905 . The Atwood machine ( or Atwood 's machine ) was
invented in 1784 by the English mathematician George Atwood as a laboratory experiment to verify the mechanical laws of motion with constant acceleration .
Atwood 's machine is a common classroom demonstration used to illustrate principles of classical mechanics . The ideal Atwood Machine consists of two objects of
mass m and m , connected by an inextensible massless string over an ideal massless pulley . When m = m , the machine is in neutral equilibrium regardless of the
position of the weights . When m ≠ m both masses experience uniform acceleration . Contents ( hide ) 1 Equation for constant acceleration 2 Equation for tension
3 Equations for a pulley with inertia and friction 3.1 Practical implementations 4 See also 5 Notes 6 External links Equation for constant acceleration ( edit )
The free body diagrams of the two hanging masses of the Atwood machine .
</item 18>

<item 19>
Atwood machine
Our sign convention , depicted by the acceleration vectors is that m accelerates downward and that m accelerates upward , as would be the case if m > m We are
able to derive an equation for the acceleration by using force analysis . If we consider a massless , inextensible string and an ideal massless pulley , the
only forces we have to consider are : tension force ( T ) , and the weight of the two masses ( W and W ) . To find an acceleration we need to consider the
forces affecting each individual mass . Using Newton 's second law ( with a sign convention of m 1 > m 2 ( \ displaystyle m_ ( 1 ) > m_ ( 2 ) ) ) we can derive
a system of equations for the acceleration ( a ) . As a sign convention , we assume that a is positive when downward for m 1 ( \ displaystyle m_ ( 1 ) ) and
upward for m 2 ( \ displaystyle m_ ( 2 ) ) .
</item 19>

<item 20>
The material explains arithmetic and weighted means, the Atwood machine’s ideal acceleration and tension, and polar area moment of inertia. It describes Earth’s
wandering rotational and magnetic poles; the geodynamo, magnetic-field structure, variation, reversals, and ancient records; interactions with solar wind, space
weather, navigation, wildlife, and geophysical surveys; and magnetic-field models and observatories. It also includes extensive geomagnetism references and
summaries of Nobel Physics laureates and prize-winning discoveries.
</item 20>
=== END ITEM id=f13e2efe9b16d11f ===
