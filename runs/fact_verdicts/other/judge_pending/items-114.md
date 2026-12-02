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

=== ITEM id=351ca0dde1c4972e ===
Gold sentences and facts:
Sentence 0: The Burzahom site is a prehistoric settlement in the village of the same name in the Srinagar District . It is 16 kilometres ( 9.9 mi ) to the northeast of Srinagar on the Naseem - Shalimar road . The elevation of the site is 1,800 metres ( 5,900 ft ) above sea - level . It is the northernmost excavated Neolithic site of India . The site is on an ancient Pleistocene lake bed . The location is in a high terrace which is part of the floodplain of the Jhelum river and has Karewa soil ( clay ) formation . The site has a commanding view of the Dal lake which is about 2 kilometres ( 1.2 mi ) away . In the Kashmiri language ' Burzahom ' means `` birch '' , a tree species ( that generally grows in the elevation range of 3,000 to 4,200 metres ( 9,800 to 13,800 ft ) in the Himalayas ) , which is found in the excavated housing area in the form of roofing material , and thus confirming the existence of the tree even in the pre-historic Neolithic times .
  Fact 0.0: The Burzahom site is a prehistoric settlement.
  Fact 0.1: The Burzahom site is in the village of the same name, in the Srinagar District.
  Fact 0.2: The Burzahom site is 16 kilometres (9.9 mi) northeast of Srinagar.
  Fact 0.3: The Burzahom site is on the Naseem-Shalimar road.
  Fact 0.4: The elevation of the Burzahom site is 1,800 metres (5,900 ft) above sea level.
  Fact 0.5: The Burzahom site is the northernmost excavated Neolithic site of India.
  Fact 0.6: The Burzahom site is on an ancient Pleistocene lake bed.
  Fact 0.7: The Burzahom site's location is in a high terrace.
  Fact 0.8: The high terrace is part of the floodplain of the Jhelum river.
  Fact 0.9: The location has Karewa soil (clay) formation.
  Fact 0.10: The Burzahom site has a commanding view of the Dal lake.
  Fact 0.11: The Dal lake is about 2 kilometres (1.2 mi) away from the site.
  Fact 0.12: In the Kashmiri language, 'Burzahom' means 'birch'.
  Fact 0.13: Birch is a tree species that generally grows in the elevation range of 3,000 to 4,200 metres (9,800 to 13,800 ft) in the Himalayas.
  Fact 0.14: Birch is found in the excavated housing area of the Burzahom site in the form of roofing material.
  Fact 0.15: The presence of birch roofing material confirms the existence of the tree even in pre-historic Neolithic times.

Retrieved items:
<item 1>
Burzahom archaeological site
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Bed
Roman mattresses were stuffed with reeds , hay , or wool . Feathers were used towards the end of the Republic , when custom demanded luxury . Small cushions
were placed at the head and sometimes at the back . The bedsteads were high and could only be ascended by the help of steps . They were often arranged for two
people , and had a board or railing at the back , as well as the raised portion at the head . The counterpanes were sometimes very costly , generally purple
embroidered with figures in gold ; and rich hangings fell to the ground masking the front . The bedsteads themselves were often of bronze inlaid with silver ,
and Elagabalus had one of solid silver . In the walls of some houses at Pompeii bed niches are found which were probably closed by curtains or sliding
partitions . Ancient Romans had various kinds of beds for repose .
</item 2>

<item 3>
Burzahom archaeological site
APH Publishing . ISBN 978 - 81 - 7648 - 537 - 1 . Singh , Upinder ( 2008 ) . A History of Ancient and Early Medieval India : From the Stone Age to the 12th
Century . Pearson Education India . ISBN 978 - 81 - 317 - 1120 - 0 . Sopory , S.K. ( 1 January 2004 ) . Glimpses Of Kashmir . APH Publishing . ISBN 978 - 81 -
7648 - 547 - 0 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Burzahom_archaeological_site&oldid=817210401 '' Categories : History of Jammu and
Kashmir Archaeological monuments in India Pre-Indus Valley Civilisation sites Hidden categories : Good articles Articles containing Georgian - language text
Coordinates on Wikidata Use dmy dates from April 2017 Talk Contents About Wikipedia বাংলা हिन्दी Nederlands Edit links This page was last edited on 26 December
2017 , at 22 : 38 .
</item 3>

<item 4>
Post and lintel
The trabeated system is a fundamental principle of Neolithic architecture , Ancient Indian architecture , Ancient Greek architecture and Ancient Egyptian
architecture . Other trabeated styles are the Persian , Lycian , Japanese , traditional Chinese , and ancient Chinese architecture , especially in northern
China , and nearly all the Indian styles . The traditions are represented in North and Central America by Mayan architecture , and in South America by Inca
architecture . In all or most of these traditions , certainly in Greece and India , the earliest versions developed using wood , which were later translated
into stone for larger and grander buildings . Timber framing , also using trusses , remains common for smaller buildings such as houses to the modern day . The
biggest disadvantage to a post and lintel construction is the limited weight that can be held up , and the small distances required between the posts . Ancient
Roman architecture 's development of the arch allowed for much larger structures to be constructed . The arcuated system spreads larger loads more effectively ,
and replaced the post and lintel trabeated system in most larger buildings and structures , until the introduction of steel girder beams in the industrial era .
</item 4>

<item 5>
Burzahom archaeological site
Some iron antiquaries were also found . Preservation ( edit ) The site is maintained in the form that has been excavated , representing the natural setting of
the Neolithic people . The exposed pits and the layout are well protected . See also ( edit ) Chirand Sothi ( archaeology ) Siswal References ( edit ) Jump up ^
`` Kashmir Valley monuments cry for care '' . Jump up ^ `` ASI report says even Neolithic Kashmir had textile industry '' . ^ Jump up to : `` Excavations --
Important -- Jammu & Kashmir '' . Archaeological Survey of India . Jump up ^ `` Burzahom Archaeological site , India : Neolithic Period finds '' . Encyclopædia
Britannica . Jump up ^ Kaw 2004 , p. 43 . Jump up ^ Singh 2008 , p. 111 . ^ Jump up to : Pande , B.M. ( 13 October 1969 ) . `` Neolithic Hunting Scene on a
Stone Slab from Burzahom , Kashmir '' ( pdf ) . University of Hawaii . Jump up ^ Kaw 2004 , p.
</item 5>

<item 6>
Burzahom archaeological site
The pottery found at the site were in an early stage of hand crafting , of the coarse variety , in steel - grey , dull red , brown , and buff colours with mat
prints at the bottom ; they were in the shape of bowl , vase and stem . The antiquities did not reveal any signs of burials sites . Late Kot - Diji type pots
were found belonging to Period Ib . Period II ( edit ) In the Period II , the finds excavated revealed that people had moved out from pit dwelling to structures
built at the ground level . However , the pits and its associated chambers formed the base floor of the superstructure , which was made up by filling the pits
and covering it with mud plaster , and occasionally painted in red ochre . Post-holes around the pits revealed that the superstructures were made of wood built
over compacted Karewa soil floors . This period also brought out , for the first time , the burial customs of the Neolithic people . Both human and animal
skeletons were found in deep oval shaped pits , located either below the floors of the dwelling units or in its precincts . These pits were filled with ash ,
stones and potsherds .
</item 6>

<item 7>
Burzahom archaeological site
These pits were filled with ash , stones and potsherds . Some of the human skulls found here had trepanning ( bored hole ) marks . In many pits , bones of dogs
and antlered deer were found along with human skeletons . The skeletons of humans were found in the burial pits in a sitting position along with bones of
animals . Pottery finds showed better finish compared to the earlier Period I . The pots were of polished black ware , mostly handmade , in the form of a dish
with stand , a high - necked jar , and so forth . Also found was a wheel turned red ware pot which contained 950 beads made from carnelian and agate ( inferred
as items for sale ) , which was thought to belong to the later part of this period . A very impressive painted pottery ware recovered from this period was a
globular red ware pot made on a turntable ; the painting on the pot was of a wild goat of black colour with long horns and hanging ears . Another pottery item
which is of interest is a polished black ware in globular shape jar with a long neck and flaring mouth .
</item 7>

<item 8>
Burzahom archaeological site
Some historians have stated that the Vedic Aryan culture extended into Kashmir , but archaeological investigation at Burzahom does not support the `` Aryans in
Kashmir '' theory The management and protection of the Burzahom site , including the buffer zones , are under the jurisdiction of the Archaeological Survey of
India and the State Department of Archaeology conforming to the Ancient Monuments and Sites Remains Act 1958 ( Amended in 2010 ) . This site was nominated on 15
April 2014 for inscription as a UNESCO World Heritage Site , and is yet to be approved . Discovery ( edit ) Pot , excavated from Burzahom with painting of a
wild goat with long horns and hanging ears . The excavation at Burzahom was carried out in both vertical ( depth wise ) and horizontal directions ; the depth
provided the stratification features while the phasing of each stratification was provided by the horizontal excavations . Four periods of continuous
occupational sequence at the site were documented over a period of 11 years of investigations from 1960 to 1971 .
</item 8>

<item 9>
Burzahom archaeological site
Khazanchi and his team of ASI from 1960 and 1971 The Burzahom archaeological site is located in the Kashmir Valley of the Indian state of Jammu and Kashmir .
Archaeological excavations have revealed four phases of cultural significance between 3000 BC and 1000 BC . Periods I and II represent the Neolithic era ;
Period IlI the Megalithic era ( of massive stone menhirs and wheel turned red pottery ) ; and Period IV relates to the early Historical Period ( Post-megalithic
period ) . The findings , recorded in stratified cultural deposits representing prehistoric human activity in Kashmir , are based on detailed investigations
that cover all aspects of the physical evidence of the site , including the ancient flora and fauna . The Burzahom site revealed the transition from the
subterranean and ground level housing features of the Neolithic people to the mudbrick structures of the Megalithic people . The large cache of tools and
implements made of bone and stone found at the site shows that the inhabitants were hunting and farming .
</item 9>

<item 10>
Burzahom archaeological site
The unearthed Antiquities ( of art , architecture , customs and rituals ) indicate that the prehistoric people of the Burzahom established contact with Central
Asia and South West Asia and also had links to the Gangetic plains and peninsular India . The interaction of local and foreign influences is demonstrated by the
art , architecture , customs , rituals and language demonstrated by some engravings on pottery and other artifacts . Some historians have stated that the Vedic
Aryan culture extended into Kashmir , but archaeological investigation at Burzahom does not support the theory . Contents ( hide ) 1 Location 2 History 3
Discovery 3.1 Period I 3.2 Period II 3.3 Period III 3.4 Period IV 4 Preservation 5 See also 6 References 7 Bibliography Location ( edit ) The Burzahom site is a
prehistoric settlement in the village of the same name in the Srinagar District . It is 16 kilometres ( 9.9 mi ) to the northeast of Srinagar on the Naseem -
Shalimar road .
</item 10>

<item 11>
Burzahom archaeological site
Thomson Paterson . The Frontier Circle of the Archaeological Survey of India made detailed investigations of the site between 1960 and 1971 ; these were carried
out by T.N. Khazanchi and his associates . The extensive excavations done at this site , unearthing stratified cultural deposits , were the first of their type
in Kashmir . In 1944 , Mortimer Wheeler , Director General of the Archaeological Survey of India had conducted the first stratified archaeological excavations
on the lines of geological model at other sites . Based on a similar model the Burzahom site has been named as the Northern Neolithic Culture in view of its
distinctive structural features with profusion of tools made of bones and stones and tools representing the ritualistic practices . Gufkral represents another
related site in the area , near the town of Tral . Also , Hariparigam , and Awantipura , in the same area , are related . Skeletal remains of Neolithic people
found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
</item 11>

<item 12>
Burzahom archaeological site
The elevation of the site is 1,800 metres ( 5,900 ft ) above sea - level . It is the northernmost excavated Neolithic site of India . The site is on an ancient
Pleistocene lake bed . The location is in a high terrace which is part of the floodplain of the Jhelum river and has Karewa soil ( clay ) formation . The site
has a commanding view of the Dal lake which is about 2 kilometres ( 1.2 mi ) away . In the Kashmiri language ' Burzahom ' means `` birch '' , a tree species (
that generally grows in the elevation range of 3,000 to 4,200 metres ( 9,800 to 13,800 ft ) in the Himalayas ) , which is found in the excavated housing area in
the form of roofing material , and thus confirming the existence of the tree even in the pre-historic Neolithic times . History ( edit ) The first excavation at
the Burzahom site was a limited exercise in 1936 , carried out by the Yale -- Cambridge Expedition headed by Helmut de Terra and Dr.
</item 12>

<item 13>
Burzahom archaeological site
The burial practices and type of tools recovered from the site were inferred as having close resemblance to those found in the North Chinese Neolithic culture .
Period I ( edit ) The remarkable find during this period was of pits which were inferred as dwelling units ; these were in circular or oval shape dug in compact
natural Karewa soil formation . Some of the deep pits had steps and ladder access to the bottom level . In some of the pits the stratification revealed ash and
charcoal layers , which denoted human occupancy . Post holes on the sides of pits at the surface level denoted the presence of superstructures covered with
thatch made of birch . Shallow pits of circular shape of 60 -- 91 centimetres ( 24 -- 36 in ) diameter adjoining the housing pits were found to contain bones of
animals and also tools made of bones ( of antlers used for making tools ) and stones ( harpoons , needles with or without eyes , awls ) . Carbon dating
established that the Neolithic culture of this site was traceable to the 3rd millennium BC , the earliest occupation at the site was dated to before 2,357 BC .
</item 13>

<item 14>
Burzahom archaeological site
Burzahom Archaeological site - wikipedia Burzahom Archaeological site Jump to : navigation , search Burzahom archaeological site برزۂہوم A pot excavated from
Burzahom Shown within India Location Srinagar , Jammu and Kashmir Coordinates 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900
Coordinates : 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900 Type Pre-historic Settlement History Periods Neolithic , Megalithic and
early Historic period . Site notes Excavation dates 1939 and from 1960 to 1971 Archaeologists de Terra and Patersonof Yale - Cambridge Expedition in 1939 and
T.N.
</item 14>

<item 15>
Burzahom archaeological site
These are : Periods I and II of the Neolithic ( Period I is called aceramic and Period II is called ceramic ) origin , particularly characterized by dwelling
pits ( the largest measuring 2.74 metres ( 9 ft 0 in ) at the top to 4.75 metres ( 15.6 ft ) at the base at a depth of 3.95 metres ( 13.0 ft ) ) ; Period III of
the Megalithic sequence noted by the free standing large stone Menhirs installed at the site by shifting boulders manually from the hills ; and Period IV of the
early Modern Period . The skeletal remains of the Neolithic humans found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
Burzahom 's ceramic industry was mostly of hunting based culture and is different from the Chinese Neolithic pottery . The economy of the people was found to be
based on hunting and gathering with a nascent stage of cultivation practices . Pottery made in Burzahom showed close affinity to those found in the Swat valley
in Pakistan , particularly in respect of its shapes and decorations of the black ware pottery .
</item 15>

<item 16>
Burzahom archaeological site
An interesting find of this period is of two standalone finished flat stone slabs . The carving on one is not distinct . The other stone slab is 48 -- 27
centimetres ( 19 -- 11 in ) which depicts , on one polished side , sketches of hunting scenes such as a hunter spearing ( with a Ker ) an antlered deer and
another hunter in the process of releasing an arrow , and a sketch of the movement of the Sun , at two levels . The carved figures are distinctly visible .
Agricultural practices were noted during the Periods I and II and crops grown were inferred as wheat , barley and lentil ; finding lentils established a link of
the Neolithic people with Central Asia , crossing over the Himalayas . The people who resided here were characterized as `` long headed dolichocranic '' . Two
female skulls , different from the male skulls , were also reported . The finds did not indicate of any external ethnic intrusions during the entire Neolithic
period but showed more affinity to the Harappan people . Burzahom represents the southernmost extent of what is known as Northern Neolithic culture of Asia .
</item 16>

<item 17>
Macedonia (ancient kingdom)
At Vergina , the ruins of three large banquet halls with marble - tiled floors ( covered in the debris of roof tiles ) with floor plan dimensions measuring
roughly 16.7 x 17.6 m ( 54.8 x 57.7 ft ) demonstrate perhaps the earliest examples of monumental triangular roof trusses , if dated before the reign of
Antigonus II Gonatas or even the onset of the Hellenistic period . Later Macedonian architecture also featured arches and vaults . The palaces of both Vergina
and Demetrias had walls made of sundried bricks , while the latter palace had four corner towers around a central courtyard in the manner of a fortified
residence fit for a king or at least a military governor . Macedonian rulers also sponsored works of architecture outside of Macedonia proper . For instance ,
following his victory at the Battle of Chaeronea ( 338 BC ) , Philip II raised a round memorial building at Olympia known as the Philippeion , decorated inside
with statues depicting him , his parents Amyntas III of Macedon and Eurydice I of Macedon , his wife Olympias , and his son Alexander the Great .
</item 17>

<item 18>
Macedonia (ancient kingdom)
Left , fragments of ancient Macedonian painted roof tiles ( raking , simas , pan-tiles ) , Archaeological Museum of Pella , Greece . Right , the Ionic capital
of a pilaster from the palace at Pella , Archaeological Museum of Pella . Macedonian architecture , although utilizing a mixture of different forms and styles
from the rest of Greece , did not represent a unique or diverging style from other ancient Greek architecture . Among the classical orders , Macedonian
architects favored the Ionic order , especially in the peristyle courtyards of private homes . There are several surviving examples , albeit in ruins , of
Macedonian palatial architecture , including a palace at the site of the capital Pella , the summer residence of Vergina near the old capital Aigeiai , and the
royal residence at Demetrias near modern Volos .
</item 18>

<item 19>
Burzahom archaeological site
Period III ( edit ) Some Megalithic Period Menhirs are next to Neolithic pits , suggesting a gradual transition between the two phases . The Menhirs , boulders
formed due the varying temperatures , were brought down from the hills with great effort by the people and installed to mark notable events of the community .
These are rough in shape , huge and of considerable weight and height , and are `` free - standing '' . Craftsmanship was superior during this period with finds
of wheel made durable hard red ware , copper objects , and tools made of bone and stone . Structures made of rubble were also found . Finds of a few copper
arrowheads indicated knowledge of metallurgy . Period IV ( edit ) Period IV ( dated to the 3rd -- 4th century AD ) , the last phase of human occupation at
Burzahom , was related to the early Historical Period . The structures built were superior compared to the earlier period , and were made from mud - bricks .
Pottery was also superior , of red ware type with slips and wheel turned . Some iron antiquaries were also found .
</item 19>

<item 20>
Burzahom archaeological site
University of Hawaii . Jump up ^ Kaw 2004 , p. 12 . ^ Jump up to : Kaw 2004 , p. 42 . ^ Jump up to : `` The Neolithic Settlement of Burzahom '' . UNESCO
Organization . Jump up ^ Sopory 2004 , p. 78 . ^ Jump up to : Kaw 2004 , p. 14 . Jump up ^ Sopory 2004 , p. 81 . Jump up ^ Kaw 2004 , p. 39 . Jump up ^ Kaw 2004
, p. 40 . ^ Jump up to : Kaw 2004 , pp. 43 -- 44 . Jump up ^ Kaw 2004 , pp. 40 -- 41 . ^ Jump up to : Singh 2008 , p. 113 . Jump up ^ Sopory 2004 , p. 79 .
Bibliography ( edit ) Kaw , M.K. ( 1 January 2004 ) . Kashmir and It 's People : Studies in the Evolution of Kashmiri Society . APH Publishing .
</item 20>
=== END ITEM id=351ca0dde1c4972e ===

=== ITEM id=4ca0724ae9c0cdb2 ===
Gold sentences and facts:
Sentence 0: The Pakistani National Assembly ( Urdu : قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority .
  Fact 0.0: The Pakistani National Assembly is the lower house of the bicameral Majlis-e-Shura.
  Fact 0.1: The Urdu name of the Pakistani National Assembly is Qaumī Asimbli'e Pākistān.
  Fact 0.2: The Majlis-e-Shura also comprises the President of Pakistan.
  Fact 0.3: The Majlis-e-Shura also comprises the Senate, which is the upper house.
  Fact 0.4: The National Assembly convenes at Parliament House in Islamabad.
  Fact 0.5: The Senate convenes at Parliament House in Islamabad.
  Fact 0.6: The National Assembly is a democratically elected body.
  Fact 0.7: The National Assembly has a total of 332 members.
  Fact 0.8: The members of the National Assembly are referred to as Members of the National Assembly (MNAs).
  Fact 0.9: 272 members of the National Assembly are directly elected.
  Fact 0.10: 70 members of the National Assembly hold reserved seats for women and religious minorities.
  Fact 0.11: A political party must secure 172 seats to obtain a majority.
  Fact 0.12: A political party must secure 172 seats to preserve a majority.

Retrieved items:
<item 1>
National Assembly of Pakistan
The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a
total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for
women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority . Members are elected through the first - past - the
- post system under universal adult suffrage , representing electoral districts known as National Assembly constituencies . According to the constitution , the
70 seats reserved for women and religious minorities are allocated to the political parties according to their proportional representation . Each National
Assembly is formed for a five - year term , commencing from the date of the first sitting , after which it is automatically dissolved . Currently the National
Assembly can not be dissolved by the President of Pakistan , it is dissolved by the Prime Minister of Pakistan . Election for 13th National Assembly was held on
18 February 2008 . On March 17 , 2013 13th National Assembly was dissolved on completion of its five - year term under Article 52 of the Constitution .
</item 1>

<item 2>
National Assembly of Pakistan
- I ) NA - 189 ( Bahawalnager - II ) NA - 190 ( Bahawalnagar - III ) NA - 191 ( Bahawalnagar - IV ) NA - 192 ( Rahim Yar Khan - I ) NA - 193 ( Rahim Yar Khan -
II ) NA - 194 ( Rahim Yar Khan - III ) NA - 195 ( Rahim Yar Khan - IV ) NA - 196 ( Rahim Yar Khan - V ) NA - 197 ( Rahim Yar Khan - VI ) National Assembly
constituencies from Sindh ( NA - 198 to NA - 258 ) NA - 198 ( Sukkur - I ) NA - 199 ( Sukkur - II ) NA - 200 ( Ghotki - I ) NA - 201 ( Ghotki - II ) NA - 202 (
Shikarpur - I ) NA - 203 ( Shikarpur - II ) NA - 204 ( Larkana - I ) NA - 205 ( Larkana - II ) NA - 206 ( Larkana - III ) NA - 207 ( Larkana - IV ) NA -
</item 2>

<item 3>
National Assembly of Pakistan
( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP ( 3 ) ANP ( 2 ) PML -- Q ( 2 ) AJIP ( 1 ) AML ( 1 ) APML ( 1 ) BNP ( 1 ) PML -- Z ( 1 ) QWP ( 1 ) Ind ( 10 ) Elections Voting
system Mixed member majoritarian ( First past the post for most seats , 60 seats reserved for women and 10 seats reserved for religious minorities by
proportional representation ) Last election 11 May 2013 Meeting place Parliament House , Islamabad Website www.na.gov.pk The Pakistani National Assembly ( Urdu
: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan
and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad .
</item 3>

<item 4>
National Assembly of Pakistan
2013 Results of the Pakistani general election , 2013 ( edit ) # Political Party Votes % Elected seats before independents joined Elected seats after
independents joined Reserved seats ( Women ) Reserved seats ( Minorities / Non-Muslims ) Total Pakistan Muslim League ( N ) 14,874,104 32.77 % 129 147 36 6 189
Pakistan Peoples Party 6,911,218 15.23 % 33 33 8 42 Pakistan Tehreek - e-Insaf 7,679,954 16.92 % 28 28 6 35 Muttahida Qaumi Movement 2,456,153 5.41 % 19 19 24 5
Jamiat Ulema - e-Islam ( F ) 1,461,371 3.22 % 11 11 15 6 Pakistan Muslim League ( F ) 1,072,846 2.36 % 5 5 0 6 7 Jamaat - e-Islami 963,909 2.12 % 0 8
Pakhtunkhwa Milli Awami Party 214,631 0.
</item 4>

<item 5>
National Assembly of Pakistan
Generally , a copy of the summon is also sent to the Members at their home address . The National Assembly can also be summoned by the Speaker of National
Assembly on a request made by at one - fourth of the total membership of the National Assembly . If the National Assembly is so requisitioned , it must be
summoned within 14 days . Procedure ( edit ) Constitutional role ( edit ) Article 50 of the Constitution provides that the Parliament of Pakistan shall consist
of President and the two Houses known as the National Assembly and the Senate . The National Assembly has an edge over the Senate by legislating exclusively on
money matters . With exception to money Bills , however , both the Houses work together to carryout the basic work of the Parliament , i.e. law making .
Legislative procedures ( edit ) The Bill relating to the Federal Legislative List can be originated in either House . If the House passed the Bill through
majority vote , it shall be transmitted to the other House . If the other House passes it without amendment , it shall be presented to the President for assent
.
</item 5>

<item 6>
National Assembly of Pakistan
- 26 ( Bannu ) NA - 27 ( Lakki Marwat ) NA - 28 ( Buner ) NA - 29 ( Swat - I ) NA - 30 ( Swat - II ) NA - 31 ( Shangla ) NA - 32 ( Chitral ) NA - 33 ( Upper Dir
- cum - Lower Dir ) NA - 34 ( Lower Dir ) NA - 35 ( Malakand ) National Assembly constituencies from Islamabad and FATA ( NA - 36 to NA - 49 ) NA - 36 ( Tribal
Area - I ) NA - 37 ( Tribal Area - II ) NA - 38 ( Tribal Area - III ) NA - 39 ( Tribal Area - IV ) NA - 40 ( Tribal Area - V ) NA - 41 ( Tribal Area - VI ) NA -
42 ( Tribal Area - VII ) NA - 43 ( Tribal Area - VIII ) NA - 44 ( Tribal Area - IX ) NA - 45 ( Tribal Area - X ) NA - 46 ( Tribal Area - XI ) NA - 47 ( Tribal
Area - XII ) NA - 48 ( Islamabad - I ) NA - 49 ( Islamabad -
</item 6>

<item 7>
National Assembly of Pakistan
( Karachi - XIII ) NA - 252 ( Karachi - XIV ) NA - 253 ( Karachi - XV ) NA - 254 ( Karachi - XVI ) NA - 255 ( Karachi - XVII ) NA - 256 ( Karachi - XVIII ) NA -
257 ( Karachi - XIX ) NA - 258 ( Karachi - XX ) National Assembly constituencies from Balochistan ( NA - 259 to NA - 272 ) NA - 259 ( Quetta ) NA - 260 ( Quetta
- cum - Chagai - cum - Mastung ) NA - 261 ( Pishin - cum - Ziarat ) NA - 262 ( Killa Abdullah ) NA - 263 ( Loralai ) NA - 264 ( Zhob - cum - Killa Saifullah )
NA - 265 ( Sibi - cum - Kohlu - cum - Dera Bugti ) NA - 266 ( Nasirabad ) NA - 267 ( Kachhi ) NA - 268 ( Kalat - cum - Mastung ) NA - 269 ( Khuzdar ) NA - 270 (
Awaran - cum - Lasbela ) NA - 271 ( Kharan -
</item 7>

<item 8>
National Assembly of Pakistan
631 0.47 % 0 9 National Peoples Party 197,829 0.44 % 0 10 Pakistan Muslim League ( Q ) 1,409,905 3.11 % 0 0 11 Awami National Party 453,057 1.00 % 0 0 12 Qaumi
Watan Party ( Sherpao ) 46,574 0.10 % 0 0 13 Pakistan Muslim League ( Z ) 128,510 0.28 % 0 0 14 National Party 61,148 0.13 % 0 0 15 Awami Muslim League Pakistan
93,046 0.20 % 0 0 16 Awami Jamhuri Ittehad Pakistan 71,175 0.16 % 0 0 17 Balochistan National Party 63,979 0.14 % 0 0 18 All Pakistan Muslim League 54,231 0.12
% 0 0 19 Independents 5,880,658 12.96 % 27 8 0 0 8 Total 45,388,
</item 8>

<item 9>
National Assembly of Pakistan
Area - XII ) NA - 48 ( Islamabad - I ) NA - 49 ( Islamabad - II ) National Assembly constituencies from the Punjab ( NA - 50 to NA - 197 ) NA - 50 ( Rawalpindi
- I ) NA - 51 ( Rawalpindi - II ) NA - 52 ( Rawalpindi - III ) NA - 53 ( Rawalpindi - IV ) NA - 54 ( Rawalpindi - V ) NA - 55 ( Rawalpindi - VI ) NA - 56 (
Rawalpindi - VII ) NA - 57 ( Attock - I ) NA - 58 ( Attock - II ) NA - 59 ( Attock - III ) NA - 60 ( Chakwal - I ) NA - 61 ( Chakwal - II ) NA - 62 ( Jhelum - I
) NA - 63 ( Jhelum - II ) NA - 64 ( Sargodha - I ) NA - 65 ( Sargodha - II ) NA - 66 ( Sargodha - III ) NA - 67 ( Sargodha - IV ) NA
</item 9>

<item 10>
National Assembly of Pakistan
96 % 27 8 0 0 8 Total 45,388,404 100 % 266 266 60 10 336 Withheld : NA - 103 , NA - 237 ; Postponed : NA - 38 ; Re-poll ordered : NA - 46 ; Terminated : NA - 83
, NA - 254 Source : Detailed Results General Elections - 2013 , Reserve Seats Women , Reserve Seats Minorities Dissolution ( edit ) National Assembly can be
dissolved at the initiative of the Prime Minister . If dissolved , new elections are conducted for the Assembly . Article 58 of the Constitution of Pakistan
deals with the dissolution of the Assembly : 58 . Dissolution of the National Assembly : ( 1 ) The President shall dissolve the National Assembly if so advised
by the Prime Minister ; and the National Assembly shall , unless sooner dissolved , stand dissolved at the expiration of forty - eight hours after the Prime
Minister has so advised .
</item 10>

<item 11>
National Assembly of Pakistan
- 4 ( Peshawar - IV ) NA - 5 ( Nowshera - I ) NA - 6 ( Nowshera - II ) NA - 7 ( Charsadda - I ) NA - 8 ( Charsadda - II ) NA - 9 ( Mardan - I ) NA - 10 ( Mardan
- II ) NA - 11 ( Mardan - III ) NA - 12 ( Swabi - I ) NA - 13 ( Swabi - II ) NA - 14 ( Kohat ) NA - 15 ( Karak ) NA - 16 ( Hangu ) NA - 17 ( Abbottabad - I ) NA
- 18 ( Abbottabad - II ) NA - 19 ( Haripur ) NA - 20 ( Mansehra - I ) NA - 21 ( Mansehra - II ) NA - 22 ( Battagram ) NA - 23 ( Kohistan ) NA - 24 ( D.I. Khan )
NA - 25 ( D.I. Khan - cum - Tank ) NA - 26 ( Bannu ) NA - 27 ( Lakki Marwat ) NA -
</item 11>

<item 12>
National Assembly of Pakistan
Education institutions Feudalism Gender discrimination Healthcare hospitals Human rights LGBT Marriage Media Naming List of Pakistanis Prostitution Religion
Social clubs Time Urbanisation Women Demographics Diaspora Ethnicity Immigration Languages Urdu Arts Architecture Cinema films Dance Festivals Folklore
Literature Mushaira Music Philosophy Textiles Theatre Lifestyle Clothing Shalwar kameez Mehndi Cuisine Etiquette Gun culture Nationalism flags public holidays
songs symbols Sports Athletics Baseball Boxing Cricket Cycling Field hockey Football Gilli - danda Golf Kabaddi Motorsport Marathon ( Lahore ) Olympics
Paralympics Polo Rugby Squash Swimming Tennis Places Botanical gardens Cemeteries Churches Forts Gurdwaras Hindu temples Libraries Mausolea and shrines Mosques
Museums Parks Stadiums World Heritage Sites Zoos Portal Commons ( hide ) Constituencies of National Assembly of Pakistan National Assembly seats by Province
National Assembly constituencies from Khyber Pakhtunkhwa ( NA - 1 to NA - 35 ) NA - 1 ( Peshawar - I ) NA - 2 ( Peshawar - II ) NA - 3 ( Peshawar - III ) NA - 4
( Peshawar - IV ) NA - 5 ( Nowshera -
</item 12>

<item 13>
National Assembly of Pakistan
pakistani.org . Retrieved 6 June 2013 . Jump up ^ `` 14th elected National Assembly 's inaugural session today '' . The News International . 1 June 2013 .
Archived from the original on 5 June 2013 . Retrieved 6 June 2013 . External links ( edit ) Official Website of the National Assembly of Pakistan Constitution
of Pakistan Pakistan topics Basic topics Alphabetical index of topics History Ancient Stone age Soanian Mehrgarh Indus Valley Indo - Iranics Indo - Aryan
Achaemenid Greco - Bactrian Maurya Gandhara Indo - Greek Indo - Scythians Indo - Parthian Kushan Indo - Sassanid Medieval Indo - Hephthalite Kamboja Rai Dynasty
Shahi Pala Solanki Muhammad bin Qasim Ghaznavid Ghurid Mamluk Khalji Tughlaq Sayyid Lodi Timurid Modern Pre-colonial Mughal East India Company Durrani Sikh
Confederacy Sikh Empire First Anglo - Afghan War First Anglo - Sikh War Second Anglo - Sikh War Rebellion Colonial British Raj Second Anglo - Afghan War Durand
Line Third Anglo - Afghan War
</item 13>

<item 14>
National Assembly of Pakistan
Apart from presiding over National Assembly debates , the Speaker may also assume the duties of Acting President , if the position is vacant ( in case the
President as well as Chairman Senate are not available ) . The current Speaker of the House is Sardar Ayaz Sadiq and the Deputy Speaker is Murtaza Javed Abbasi
, both are from the PML - N . Sessions ( edit ) The life of National Assembly is divided into sessions . It had to meet for 130 days before the First Amendment
passed on 8 May 1974 in the constitution of 1973 . According to this Amendment , maximum duration between successive sessions was reduced to 90 days from 130
days , and there must be at least three sessions in a year . A session of the National Assembly is summoned by the President of Pakistan under Article 54 ( 1 )
of the Constitution . In the summoning order the President gives the date , time and place ( which is usually the Parliament House ) , for the National Assembly
to meet . The date and time for the summoning of the National Assembly is immediately announced over Radio and Television .
</item 14>

<item 15>
National Assembly of Pakistan
National Assembly of Pakistan - wikipedia National Assembly of Pakistan Jump to : navigation , search For List of MNAs elected in Pakistani general election ,
2013 , see List of MNAs elected in Pakistani general election , 2013 . National Assembly of Pakistan قومی اسمبلئ پاکستان ‬ 14th National Assembly of Pakistan
Type Type Lower house of the Parliament of Pakistan Leadership Speaker Ayaz Sadiq ( PML - N ) Since 9 November 2015 Deputy Speaker Javed Abbasi ( PML - N )
Since 3 June 2013 Leader of House Shahid Khaqan Abbasi ( PML - N ) Since 1 August 2017 Leader of Opposition Khurshid Shah ( PPP ) Since 7 June 2013 Structure
Seats 332 ( 3 vacant ) Political groups Government Coalition ( 209 ) PML -- N ( 188 ) JUI -- F ( 13 ) PML -- F ( 5 ) NPP ( 2 ) NP ( 1 ) Opposition ( 130 ) PPP (
47 ) PTI ( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP (
</item 15>

<item 16>
National Assembly of Pakistan
The committees have also been empowered to invite or summon before it any member or any other person having a special interest in relation to any matter under
its consideration and may hear expert evidence and hold public hearing . Composition and elections ( edit ) The composition of the National Assembly is
specified in Article 51 of the Constitution of Pakistan . There are a total of 332 seats in the National Assembly . Of these , 272 are filled by direct
elections . In addition , the Pakistani Constitution reserves 10 seats for religious minorities and 60 seats for women , to be filled by proportional
representation among parties with more than 5 % of the vote . As of 2006 , there are 72 women members in the Assembly . Members of the National Assembly are
elected by the people in competitive multi-party elections , to be held at most five years apart on universal adult franchise . To be a member of electoral
college , according to Article 62 of the Constitution , candidates must be citizens of Pakistan and not less than 18 years of age . 2013 election ( edit ) Main
article : Pakistani general election , 2013 Results of the Pakistani general election ,
</item 16>

<item 17>
National Assembly of Pakistan
The Public Accounts Committee has a special role to review the report of the Auditor General . Senate , the upper house of the Parliament , has equal
representation from the federating units balancing the provincial inequality in the National Assembly , where the number of members is based on population of
the provinces . The Senate 's role is to promote national cohesion and harmony , and work as a stabilizing factor of the federation . The Senate numbers a total
of 104 members who serve six - year terms which are alternated so that half the senators are up for re-election by the electoral college every three years . The
National Assembly consists of 332 members . The Constitution empowers the President to dissolve the National Assembly , but the Senate is not subject to
dissolution . Only the Parliament can amend the Constitution , by two - thirds majority vote separately in each House . Members of National Assembly ( edit )
See also : List of Pakistan National Assembly Seats Qualifications ( edit ) The Constitution of Pakistan lists a number of requirements for members of the
National Assembly in Article 62 .
</item 17>

<item 18>
National Assembly of Pakistan
( Awaran - cum - Lasbela ) NA - 271 ( Kharan - cum - Panjgur ) NA - 272 ( Kech - cum - Gwadar ) Election Commission of Pakistan Lower houses of national
legislatures Federal Argentina Australia Austria Belgium Bosnia and Herzegovina Brazil Canada Ethiopia Germany India Malaysia Mexico Nepal Nigeria Pakistan
Russia Somalia South Sudan Sudan Switzerland United States Unitary Afghanistan Algeria Antigua and Barbuda Bahamas Bahrain Barbados Belarus Belize Bhutan
Bolivia Burundi Cambodia Cameroon Central African Republic Chile Colombia Democratic Republic of the Congo Republic of the Congo Czech Republic Dominican
Republic Equatorial Guinea France Gabon Grenada Haiti Indonesia Ireland Italy Ivory Coast Jamaica Japan Jordan Kazakhstan Kenya Lesotho Liberia Madagascar
Mauritania Morocco Myanmar Namibia Netherlands New Zealand Oman Palau Paraguay Philippines Poland Romania Rwanda Saint Lucia Slovenia South Africa Spain
Swaziland Tajikistan Trinidad and Tobago United Kingdom Uruguay Uzbekistan Zimbabwe Dependent and other territories American Samoa Bermuda Isle of Man Northern
Mariana Islands Puerto Rico Non-UN states Somaliland Related Bicameralism Unicameralism List of legislatures by country National upper houses National bicameral
legislatures National unicameral legislatures ISNI : 0000 0004
</item 18>

<item 19>
National Assembly of Pakistan
Pakistani general election , 2013 ( for the 14th National Assembly ) was held on May 11 , 2013 . Members of 14th National Assembly took oath on June 1 , 2013 .
Contents ( hide ) 1 History 2 Powers 3 Members of National Assembly 3.1 Qualifications 3.2 Tenure 4 Speaker and Deputy Speaker 5 Sessions 6 Procedure 6.1
Constitutional role 6.2 Legislative procedures 7 Leaders 7.1 Leader of the House 7.2 Leader of the Opposition 8 Committees 9 Composition and elections 10 2013
election 10.1 Results of the Pakistani general election , 2013 11 Dissolution 12 Seat distribution 13 See also 14 Notes 15 External links History ( edit )
Pakistan This article is part of a series on the politics and government of Pakistan Constitution Parliament ( show ) Senate Chairman : Raza Rabbani Deputy
Chairman : Abdul Ghafoor Haideri National Assembly Speaker : Sardar A. Sadiq Deputy Speaker : Murtaza Javed Abbasi Government ( show ) President ( list )
Mamnoon Hussain Prime Minister ( list )
</item 19>

<item 20>
National Assembly of Pakistan
Seat distribution ( edit ) In the 14th Assembly , the seats have been allocated among the four provinces , federally - administered area , and capital territory
of Pakistan as follows : Province General Women Total Punjab 148 35 183 Sindh 61 14 75 KPK 35 8 43 Balochistan 14 17 FATA 12 - 12 Federal Capital - See also (
edit ) Speaker of National Assembly Senate of Pakistan Politics of Pakistan Prime Minister of Pakistan Constitution of Pakistan President of Pakistan Supreme
Court of Pakistan Pakistan Bar Council Punjab Bar Council Supreme Court Bar Association of Pakistan List of Pakistan National Assembly Seats List of provincial
governments of Pakistan showing provincial assemblies Notes ( edit ) ^ Jump up to : `` PML - N 's Ayaz Sadiq elected Speaker , Murtaza Abbasi Deputy Speaker in
NA '' . Dawn News . 3 June 2013 . Retrieved 6 June 2013 . Jump up ^ `` PPP 's Khursheed Shah declared leader of opposition in NA '' . Dawn News . 7 June 2013 .
Retrieved 7 June 2013 .
</item 20>
=== END ITEM id=4ca0724ae9c0cdb2 ===

=== ITEM id=ff516715db7d5563 ===
Gold sentences and facts:
Sentence 0: The Cathedral and Metropolitical Church of Saint Peter in York, commonly known as York Minster, is the cathedral of York, England, and is one of the largest of its kind in Northern Europe.
  Fact 0.0: The Cathedral and Metropolitical Church of Saint Peter in York is commonly known as York Minster.
  Fact 0.1: York Minster is the cathedral of York, England.
  Fact 0.2: York Minster is one of the largest cathedrals of its kind in Northern Europe.
Sentence 1: The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.
  Fact 1.0: The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.

Retrieved items:
<item 1>
York Minster
The Cathedral and Metropolitical Church of Saint Peter in York, commonly known as York Minster, is the cathedral of York, England, and is one of the largest of
its kind in Northern Europe.

 The minster is the seat of the Archbishop of York, the second-highest office of the Church of England, and is the mother church for the Diocese of York and the
Province of York.

 It is run by a dean and chapter, under the Dean of York.

 The title "minster" is attributed to churches established in the Anglo-Saxon period as missionary teaching churches, and serves now as an honorific title.

 Services in the minster are sometimes regarded as on the High Church or Anglo-Catholic end of the Anglican continuum.
</item 1>

<item 2>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 2>

<item 3>
Guildford Cathedral
The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.

 The Lord Onslow donated the land on which the Cathedral was built with a covenant for this purpose.

 Designed by Sir Edward Maufe and built between 1936 and 1961, it is the seat of the Diocese of Guildford.
</item 3>

<item 4>
Brentwood Cathedral
The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.

 It is the seat of the Diocese of Brentwood.
</item 4>

<item 5>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 5>

<item 6>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 6>

<item 7>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 7>

<item 8>
The entries span UK transport, places, churches and heritage: Rosyth station serves the naval dockyard; Wood Green and Hounsfield Heights/Briar Hill are
described, as are West Midlands railways and Black Country attractions. Church histories include St Paul’s London and Rockhampton, Guildford Cathedral, York
Minster, and churches in Karlsøy, Manhattan, Istanbul, Ballston Spa and Iowa City. Other subjects include marine-freight firms, City Cruises, London landmarks,
ecc
</item 8>

<item 9>
Grays Court, York
Grays Court is a Grade I listed ancient house in the middle of York, England, near York Minster, behind the Treasurer's House next to the city walls.

 Grays Court is possibly the oldest continuously occupied house in the United Kingdom.

 Dating back in part to 1080 and commissioned by the first Norman Archbishop of York to provide the official residence for the Treasurers of York Minster, the
house has a significant history.

 The house was surrendered to the Crown on 26 May 1547 and the last of the mediaeval Treasurers, William Clyff, resigned.

 The first post-Reformation owner was Edward Seymour, Duke of Somerset.

 He was given the house in 1547 by King Edward VI, the son of King Henry VIII.
</item 9>

<item 10>
Diocese of Guildford
The Diocese of Guildford is a Church of England diocese covering nine of the eleven districts in Surrey, much of north-east Hampshire and a parish in Greater
London.

 The cathedral is Guildford Cathedral and the bishop is the Bishop of Guildford.

 Of the two provinces of the church it falls within the Province of Canterbury.
</item 10>

<item 11>
York Minster, the vast cathedral and seat of the Archbishop of York, is a major historic landmark in York, England. Its 1955 astronomical clock commemorates
Second World War airmen from northern England. A small specialised police force protects the Minster. Nearby, the Grade I listed Old Palace houses the Minster’s
library, archives and conservation facilities; Grays Court, partly dating to 1080, was built for the Minster’s treasurers. “Minster” began
</item 11>

<item 12>
Diocese of Salisbury
The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.

 The diocese covers most of Dorset (excepting the deaneries of Bournemouth and Christchurch, which fall within the Diocese of Winchester), and most of Wiltshire
(excepting a part in the north and Swindon).

 The diocese is led by the Bishop of Salisbury (Nick Holtam) and the diocesan synod.

 The bishop's seat is at Salisbury Cathedral.
</item 12>

<item 13>
York
York ( ) is a historic walled city at the confluence of the rivers Ouse and Foss in North Yorkshire, England.

 The municipality is the traditional county town of the historic county of Yorkshire to which it gives its name.

 The city has a rich heritage and has provided the backdrop to major political events in England throughout much of its two millennia of existence.

 The city offers a wealth of historic attractions, of which York Minster is the most prominent, and a variety of cultural and sporting activities making it a
popular tourist destination for millions.
</item 13>

<item 14>
Guildford Cathedral, designed by Edward Maufe and built 1936–1961 on land donated by Lord Onslow, is the Church of England Diocese of Guildford’s seat. Its
exterior features sculpture by notable mid-century artists. Dean Dianna Gwilliams leads its chapter; Lanesborough School is its choir school. Barry Rose
established its choir and daily sung worship, while organist Katherine Dienes is the first woman to hold a Church of England cathedral’s senior musical post.
The
</item 14>

<item 15>
The entries cover British and Australian church heritage. London’s St Paul’s, founded on the site of a church dating to 604, is Wren’s Grade I-listed Baroque
cathedral, rebuilt after the Great Fire. Rockhampton’s St Paul’s Cathedral (1883–1953) and adjacent hall (built circa 1900) are Queensland-listed. Augustine
became Canterbury’s first archbishop in 597. Other cathedrals include medieval Lichfield (England’s only
</item 15>

<item 16>
York Minster astronomical clock
The York Minster astronomical clock was installed in the North Transept of York Minster in 1955.

 It was first conceived in 1944 and designed by R d'E Atkinson, chief assistant at the Royal Greenwich Observatory.

 The clock is a memorial to the airmen operating from bases in Yorkshire, Durham, and Northumberland who were killed in action during World War II.
</item 16>

<item 17>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 17>

<item 18>
Chelmsford Cathedral
Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.

 It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
</item 18>

<item 19>
Old Palace (York)
The Old Palace in the city of York, North Yorkshire, England, is also known as the Minster Library and is in Dean's Park.

 It houses York Minster’s library and archives as well as the Collections Department and conservation studio.

 Its name is a new one and renders homage to the part of the building that used to be the chapel of the Archbishop of York, which was built in the 13th century.

 It was refurbished in 1810 and shortly thereafter became the home of the Minster library.

 Notable items held in the collection include cathedral records dating to back to 1150 and a copy of the 1631 Wicked Bible.

 It is a Grade I listed building.

 An extension was added in 1998.
</item 19>

<item 20>
York Minster Police
York Minster Police is a small, specialised cathedral constabulary responsible for policing York Minster in York, United Kingdom.
</item 20>
=== END ITEM id=ff516715db7d5563 ===

=== ITEM id=e8ca905859703c9e ===
Gold sentences and facts:
Sentence 0: The Super Bowl LI Halftime show took place on February 5 , 2017 , at NRG Stadium in Houston , Texas as part of Super Bowl LI . The show was headlined by Lady Gaga , who performed a medley of her songs , including newer material from her most recent studio album Joanne .
  Fact 0.0: The Super Bowl LI Halftime show took place on February 5, 2017.
  Fact 0.1: The Super Bowl LI Halftime show took place at NRG Stadium in Houston, Texas.
  Fact 0.2: The Super Bowl LI Halftime show took place as part of Super Bowl LI.
  Fact 0.3: The Super Bowl LI Halftime show was headlined by Lady Gaga.
  Fact 0.4: Lady Gaga performed a medley of her songs at the Super Bowl LI Halftime show.
  Fact 0.5: The medley included newer material from Lady Gaga's most recent studio album, Joanne.

Retrieved items:
<item 1>
Super Bowl LI halftime show
Billboard . Archived from the original on February 6 , 2017 . Retrieved February 5 , 2017 . Jump up ^ `` Super Bowl LI Halftime Show Credits And Staff '' . Live
Design . Archived from the original on February 21 , 2017 . Retrieved February 21 , 2017 . External links ( edit ) Wikimedia Commons has media related to Super
Bowl LI halftime show . Do n't Worry About What ' Joanne ' Songs Lady Gaga Is Gonna Perform at the Super Bowl Billboard Super Bowl LI Halftime Show 2017 Staging
Technical Drawings Live Design Super Bowl LI Halftime Show Set Drawings Live Design Will Lady Gaga 's Drones Win a Lion ?
</item 1>

<item 2>
Super Bowl LI halftime show
With 117.5 million television viewers , the Super Bowl LI halftime show was the second most - watched Super Bowl halftime show behind Katy Perry 's and had
higher average viewership than the game itself . Contents ( hide ) 1 Synopsis 2 Background 3 Development 3.1 Conception 3.2 Rehearsals 3.3 Fashion 3.4
Multimedia 3.5 Drones 4 Critical response 5 Commercial reception 6 Set list 7 Personnel 8 See also 9 References 10 External links Synopsis ( edit ) NRG Stadium
, where the Super Bowl LI and the halftime show took place The halftime show started on the roof of NRG Stadium . Gaga started singing `` God Bless America ''
as drones swarm behind her emitting red , blue and white color . She then sang Woody Guthrie 's `` This Land Is Your Land '' , followed by the ending of the
Pledge of Allegiance : `` One nation under God , indivisible , with liberty and justice for all '' . Gaga then dove from the rooftop as the drones behind formed
the design of the US flag .
</item 2>

<item 3>
Super Bowl LI halftime show
Super Bowl LI halftime show - wikipedia Super Bowl LI halftime show Jump to : navigation , search Super Bowl LI halftime show Date February 5 , 2017 Location
Houston , Texas Venue NRG Stadium Headliner Lady Gaga Sponsor Pepsi Director Hamish Hamilton Producer Ricky Kirshner Super Bowl halftime show chronology 50 (
2016 ) LI ( 2017 ) LII ( 2018 ) The Super Bowl LI Halftime show took place on February 5 , 2017 , at NRG Stadium in Houston , Texas as part of Super Bowl LI .
The show was headlined by Lady Gaga , who performed a medley of her songs , including newer material from her most recent studio album Joanne . Gaga 's
performance was critically acclaimed , with media outlets praising the show for demonstrating her artistic and musical qualities , and some arguing that it
ranked among the top Super Bowl halftime performances in history . The show was also noted for its acknowledgment of the LGBT community , the use of a swarm of
lighting - equipped drones for a pre-recorded intro scene , and its perceived political undertones .
</item 3>

<item 4>
Super Bowl LI halftime show
Barnhart recalled that `` ( the ) show was a little more complicated this year , due to the amount of scenery that we normally do n't have on a halftime show ''
, but it was better since there were no video backdrops . All around the roof of NRG Stadium , an array of 36 Clay Paky Sharpy fixtures were added , which lit
the Houston night skyline with light beams . Barnhart also arranged a backlight array fixture , using Philips Vari - Lite VL4000 and PRG Best Boy . LED tape was
used around the main production area . They were controlled by the lighting team and could light the stage from afar . Director Hamish Hamilton and his crew
devised their own way of capturing and transmitting the show for the live audience . Drones ( edit ) See also : Quadcopter § Art For performing on top of NRG
Stadium , Gaga was accompanied by a fleet of 300 synchronized , LED - equipped `` Shooting Star '' quadcopter drones provided by Intel , which formed an image
of the American flag behind the singer . It marked the first time that the drones had been used as part of a television broadcast .
</item 4>

<item 5>
Super Bowl LI halftime show
Jesus Arroyo , Arturo Martinez , Jeff Haas , Anthony Pozos , Micky Dymond , Staging Technician / Fabricator : Julio Roch LED Technicians : Zack Eastland , Blake
Chandler See also ( edit ) 2017 in American music 2017 in American television References ( edit ) Jump up ^ Nelson , Jeff ( October 4 , 2016 ) . `` Lady Gaga
Hopes to Deliver ' Powerful ' Super Bowl Halftime Show Like Greats Michael Jackson , Bruce Springsteen '' . People . Archived from the original on November 9 ,
2016 . Retrieved November 9 , 2016 . Jump up ^ Wooton , Dan ( August 8 , 2016 ) . `` Adele set to perform at the Super Bowl show as ' desperate ' chiefs bid to
land Brit star '' . The Sun . Archived from the original on November 9 , 2016 . Retrieved November 8 , 2016 . Jump up ^ `` Adele Reveals She Turned Down Super
Bowl 51 Halftime Gig '' . Rolling Stone . August 14 , 2016 .
</item 5>

<item 6>
Super Bowl LI halftime show
Retrieved October 1 , 2016 . Jump up ^ Halperin , Shirley ( September 29 , 2016 ) . `` It 's Official : Lady Gaga to Headline 2017 Super Bowl Halftime Show '' .
The Hollywood Reporter . Retrieved November 8 , 2016 . ^ Jump up to : Atkinson , Katie ( February 5 , 2017 ) . `` Super Bowl Halftime Will Be ' Uniquely Lady
Gaga ' : Pepsi Execs Promise ' One of the Greatest Halftime Shows Ever ' '' . Billboard . Archived from the original on February 21 , 2017 . Retrieved February
16 , 2017 . Jump up ^ Feeney , Nolan ( October 21 , 2016 ) . `` Lady Gaga : Joanne sealed my Super Bowl halftime show deal '' . Entertainment Weekly . Archived
from the original on November 23 , 2016 . Retrieved November 10 , 2016 . ^ Jump up to : Fisher , Kendall ( January 31 , 2017 ) .
</item 6>

<item 7>
Super Bowl LI halftime show
Toman also took into account the total time it usually takes for the show -- seven minutes for set up , 12 minutes for the main show , and another seven minutes
to dismantle -- and believed the singer could deliver `` power , punch , performance , singing , lights '' within that time frame . Pepsi sponsored the halftime
show for the fifth - consecutive year . Development ( edit ) Conception ( edit ) A long shot view of the stage during the performance of `` Just Dance '' in the
halftime show In October 2016 , Gaga told Entertainment Weekly she wanted to give `` the best show for the football fans , the ones that are watching at home ''
. Although indecisive about the set list , the singer wanted to play a mixture of her past and recent songs . She also confirmed that the NFL had heard Joanne
before its release , and decided to offer the halftime performance slot . Inspiration came from previous halftime show performances by Michael Jackson , Diana
Ross , and Bruce Springsteen , with Gaga remarking that she loved `` all the ( past shows ) '' .
</item 7>

<item 8>
Super Bowl LI halftime show
Martens and Vera Wang made it a point . Multimedia ( edit ) During `` Million Reasons '' a field cast used Glow Motion LED Batons , creating a three -
dimensional moving pixels show . The production work on the show was done by designers Bruce Rodgers of Tribe Inc. and LeRoy Bennett , and lighting designer Bob
Barnhart of 22 Degrees . The stage was created by All Access Staging & Productions , who had also created previous Super Bowl halftime stages . Key features of
the stage consisted of a main platform , two towers , three star - shaped side stages , a piano dome and a stage lift . The towers were around 30 feet ( 9.1 m )
tall and could be carried by carts to the field for set - up . All Access had only 4.5 weeks to create the whole piece with the main stage itself , and required
17 trucks for storage and transport . The show utilized LED system from Verrents and sound by ATK Audio tek . Around 5,000 LED lights were embedded in the stage
, which was a record number . Special effects group Strictly FX was behind all the pyrotechnics .
</item 8>

<item 9>
Super Bowl LI halftime show
Live Design . Archived from the original on February 21 , 2017 . Retrieved February 20 , 2017 . Jump up ^ Orne , Neil ( February 6 , 2017 ) . `` Nashville
company played huge role in Super Bowl halftime show '' . WKRN - TV . Archived from the original on February 21 , 2017 . Retrieved February 20 , 2017 . Jump up
^ Sandberg , Marian ( February 5 , 2017 ) . `` Super Bowl LI Halftime Show 2017 Lighting Network System '' . Live Design . Archived from the original on
February 21 , 2017 . Retrieved February 20 , 2017 . ^ Jump up to : Lampert - Greaux , Ellen ( February 5 , 2017 ) . `` Bob Barnhart On The Super Bowl LI
Halftime Show '' . Live Design . Archived from the original on February 15 , 2017 . Retrieved February 20 , 2017 .
</item 9>

<item 10>
Super Bowl LI halftime show
Gaga joined them wearing a football inspired costume and performed the track . As fireworks erupted heralding the end of the show , Gaga reached the edge of the
stage , shouted `` Super Bowl 51 '' , dropped her microphone , and jumped off stage catching a football . Background ( edit ) Gaga after performing the US
national anthem at the Super Bowl 50 on February 7 , 2016 Around August 2016 , media started reporting that singer Adele was in discussion with the National
Football League ( NFL ) to perform at the Super Bowl LI halftime show , to be held on February 5 , 2017 , at Houston 's NRG Stadium ; the show was sponsored by
Pepsi Zero Sugar . A representative from the NFL said that `` organisers are doing absolutely everything they can to try to persuade her to sign up '' . During
her Adele Live 2016 concert tour at Los Angeles , Adele clarified that although she had been offered to perform by the NFL , she had declined since she did not
believe herself to be suitable for the halftime show . The NFL also explained that they had not signed any musician till then and were still in discussion with
several artists .
</item 10>
=== END ITEM id=e8ca905859703c9e ===
