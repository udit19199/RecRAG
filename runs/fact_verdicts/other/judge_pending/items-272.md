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

=== ITEM id=a7c78129ed1878a6 ===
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
Macedonia (ancient kingdom)
At Vergina , the ruins of three large banquet halls with marble - tiled floors ( covered in the debris of roof tiles ) with floor plan dimensions measuring
roughly 16.7 x 17.6 m ( 54.8 x 57.7 ft ) demonstrate perhaps the earliest examples of monumental triangular roof trusses , if dated before the reign of
Antigonus II Gonatas or even the onset of the Hellenistic period . Later Macedonian architecture also featured arches and vaults . The palaces of both Vergina
and Demetrias had walls made of sundried bricks , while the latter palace had four corner towers around a central courtyard in the manner of a fortified
residence fit for a king or at least a military governor . Macedonian rulers also sponsored works of architecture outside of Macedonia proper . For instance ,
following his victory at the Battle of Chaeronea ( 338 BC ) , Philip II raised a round memorial building at Olympia known as the Philippeion , decorated inside
with statues depicting him , his parents Amyntas III of Macedon and Eurydice I of Macedon , his wife Olympias , and his son Alexander the Great .
</item 1>

<item 2>
Burzahom archaeological site
APH Publishing . ISBN 978 - 81 - 7648 - 537 - 1 . Singh , Upinder ( 2008 ) . A History of Ancient and Early Medieval India : From the Stone Age to the 12th
Century . Pearson Education India . ISBN 978 - 81 - 317 - 1120 - 0 . Sopory , S.K. ( 1 January 2004 ) . Glimpses Of Kashmir . APH Publishing . ISBN 978 - 81 -
7648 - 547 - 0 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Burzahom_archaeological_site&oldid=817210401 '' Categories : History of Jammu and
Kashmir Archaeological monuments in India Pre-Indus Valley Civilisation sites Hidden categories : Good articles Articles containing Georgian - language text
Coordinates on Wikidata Use dmy dates from April 2017 Talk Contents About Wikipedia বাংলা हिन्दी Nederlands Edit links This page was last edited on 26 December
2017 , at 22 : 38 .
</item 2>

<item 3>
Burzahom archaeological site
Thomson Paterson . The Frontier Circle of the Archaeological Survey of India made detailed investigations of the site between 1960 and 1971 ; these were carried
out by T.N. Khazanchi and his associates . The extensive excavations done at this site , unearthing stratified cultural deposits , were the first of their type
in Kashmir . In 1944 , Mortimer Wheeler , Director General of the Archaeological Survey of India had conducted the first stratified archaeological excavations
on the lines of geological model at other sites . Based on a similar model the Burzahom site has been named as the Northern Neolithic Culture in view of its
distinctive structural features with profusion of tools made of bones and stones and tools representing the ritualistic practices . Gufkral represents another
related site in the area , near the town of Tral . Also , Hariparigam , and Awantipura , in the same area , are related . Skeletal remains of Neolithic people
found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
</item 3>

<item 4>
Burzahom archaeological site
Period III ( edit ) Some Megalithic Period Menhirs are next to Neolithic pits , suggesting a gradual transition between the two phases . The Menhirs , boulders
formed due the varying temperatures , were brought down from the hills with great effort by the people and installed to mark notable events of the community .
These are rough in shape , huge and of considerable weight and height , and are `` free - standing '' . Craftsmanship was superior during this period with finds
of wheel made durable hard red ware , copper objects , and tools made of bone and stone . Structures made of rubble were also found . Finds of a few copper
arrowheads indicated knowledge of metallurgy . Period IV ( edit ) Period IV ( dated to the 3rd -- 4th century AD ) , the last phase of human occupation at
Burzahom , was related to the early Historical Period . The structures built were superior compared to the earlier period , and were made from mud - bricks .
Pottery was also superior , of red ware type with slips and wheel turned . Some iron antiquaries were also found .
</item 4>

<item 5>
Stone Age
Kiva Standing stones megalith row Stonehenge Pyramid Dwellings Neolithic architecture British megalith architecture Nordic megalith architecture Burdei Cave
Cliff dwelling Dugout Hut Quiggly hole Jacal Longhouse Mud brick Mehrgarh Neolithic long house Pit - house Pueblitos Pueblo Rock shelter Blombos Cave Abri de la
Madeleine Sibudu Cave Stone roof Roundhouse Stilt house Alp pile dwellings Wattle and daub Water management Check dam Cistern Flush toilet Reservoir Water well
Other architecture Archaeological features Broch Burnt mound fulacht fiadh Causewayed enclosure Tor enclosure Circular enclosure Goseck Cursus Henge
Thornborough Oldest buildings Megalithic architectural elements Midden Timber circle Timber trackway Sweet Track Arts and culture Material goods Baskets
Beadwork Beds Chalcolithic Clothing / textiles timeline Cosmetics Glue Hides shoes Ötzi Jewelry amber use Mirrors Pottery Cardium Grooved ware Linear Jōmon
Unstan ware Sewing needle Weaving Wine Winery wine press Prehist Art Art of the Upper Paleolithic Art of the Middle Paleolithic Blombos Cave List of Stone Age
art Bird stone Bradshaw rock paintings Cairn
</item 5>

<item 6>
Bed
Roman mattresses were stuffed with reeds , hay , or wool . Feathers were used towards the end of the Republic , when custom demanded luxury . Small cushions
were placed at the head and sometimes at the back . The bedsteads were high and could only be ascended by the help of steps . They were often arranged for two
people , and had a board or railing at the back , as well as the raised portion at the head . The counterpanes were sometimes very costly , generally purple
embroidered with figures in gold ; and rich hangings fell to the ground masking the front . The bedsteads themselves were often of bronze inlaid with silver ,
and Elagabalus had one of solid silver . In the walls of some houses at Pompeii bed niches are found which were probably closed by curtains or sliding
partitions . Ancient Romans had various kinds of beds for repose .
</item 6>

<item 7>
Burzahom archaeological site
The burial practices and type of tools recovered from the site were inferred as having close resemblance to those found in the North Chinese Neolithic culture .
Period I ( edit ) The remarkable find during this period was of pits which were inferred as dwelling units ; these were in circular or oval shape dug in compact
natural Karewa soil formation . Some of the deep pits had steps and ladder access to the bottom level . In some of the pits the stratification revealed ash and
charcoal layers , which denoted human occupancy . Post holes on the sides of pits at the surface level denoted the presence of superstructures covered with
thatch made of birch . Shallow pits of circular shape of 60 -- 91 centimetres ( 24 -- 36 in ) diameter adjoining the housing pits were found to contain bones of
animals and also tools made of bones ( of antlers used for making tools ) and stones ( harpoons , needles with or without eyes , awls ) . Carbon dating
established that the Neolithic culture of this site was traceable to the 3rd millennium BC , the earliest occupation at the site was dated to before 2,357 BC .
</item 7>

<item 8>
Burzahom archaeological site
Burzahom Archaeological site - wikipedia Burzahom Archaeological site Jump to : navigation , search Burzahom archaeological site برزۂہوم A pot excavated from
Burzahom Shown within India Location Srinagar , Jammu and Kashmir Coordinates 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900
Coordinates : 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900 Type Pre-historic Settlement History Periods Neolithic , Megalithic and
early Historic period . Site notes Excavation dates 1939 and from 1960 to 1971 Archaeologists de Terra and Patersonof Yale - Cambridge Expedition in 1939 and
T.N.
</item 8>

<item 9>
Burzahom archaeological site
These are : Periods I and II of the Neolithic ( Period I is called aceramic and Period II is called ceramic ) origin , particularly characterized by dwelling
pits ( the largest measuring 2.74 metres ( 9 ft 0 in ) at the top to 4.75 metres ( 15.6 ft ) at the base at a depth of 3.95 metres ( 13.0 ft ) ) ; Period III of
the Megalithic sequence noted by the free standing large stone Menhirs installed at the site by shifting boulders manually from the hills ; and Period IV of the
early Modern Period . The skeletal remains of the Neolithic humans found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
Burzahom 's ceramic industry was mostly of hunting based culture and is different from the Chinese Neolithic pottery . The economy of the people was found to be
based on hunting and gathering with a nascent stage of cultivation practices . Pottery made in Burzahom showed close affinity to those found in the Swat valley
in Pakistan , particularly in respect of its shapes and decorations of the black ware pottery .
</item 9>

<item 10>
Burzahom archaeological site
The elevation of the site is 1,800 metres ( 5,900 ft ) above sea - level . It is the northernmost excavated Neolithic site of India . The site is on an ancient
Pleistocene lake bed . The location is in a high terrace which is part of the floodplain of the Jhelum river and has Karewa soil ( clay ) formation . The site
has a commanding view of the Dal lake which is about 2 kilometres ( 1.2 mi ) away . In the Kashmiri language ' Burzahom ' means `` birch '' , a tree species (
that generally grows in the elevation range of 3,000 to 4,200 metres ( 9,800 to 13,800 ft ) in the Himalayas ) , which is found in the excavated housing area in
the form of roofing material , and thus confirming the existence of the tree even in the pre-historic Neolithic times . History ( edit ) The first excavation at
the Burzahom site was a limited exercise in 1936 , carried out by the Yale -- Cambridge Expedition headed by Helmut de Terra and Dr.
</item 10>

<item 11>
Burzahom archaeological site
Khazanchi and his team of ASI from 1960 and 1971 The Burzahom archaeological site is located in the Kashmir Valley of the Indian state of Jammu and Kashmir .
Archaeological excavations have revealed four phases of cultural significance between 3000 BC and 1000 BC . Periods I and II represent the Neolithic era ;
Period IlI the Megalithic era ( of massive stone menhirs and wheel turned red pottery ) ; and Period IV relates to the early Historical Period ( Post-megalithic
period ) . The findings , recorded in stratified cultural deposits representing prehistoric human activity in Kashmir , are based on detailed investigations
that cover all aspects of the physical evidence of the site , including the ancient flora and fauna . The Burzahom site revealed the transition from the
subterranean and ground level housing features of the Neolithic people to the mudbrick structures of the Megalithic people . The large cache of tools and
implements made of bone and stone found at the site shows that the inhabitants were hunting and farming .
</item 11>

<item 12>
Burzahom archaeological site
The unearthed Antiquities ( of art , architecture , customs and rituals ) indicate that the prehistoric people of the Burzahom established contact with Central
Asia and South West Asia and also had links to the Gangetic plains and peninsular India . The interaction of local and foreign influences is demonstrated by the
art , architecture , customs , rituals and language demonstrated by some engravings on pottery and other artifacts . Some historians have stated that the Vedic
Aryan culture extended into Kashmir , but archaeological investigation at Burzahom does not support the theory . Contents ( hide ) 1 Location 2 History 3
Discovery 3.1 Period I 3.2 Period II 3.3 Period III 3.4 Period IV 4 Preservation 5 See also 6 References 7 Bibliography Location ( edit ) The Burzahom site is a
prehistoric settlement in the village of the same name in the Srinagar District . It is 16 kilometres ( 9.9 mi ) to the northeast of Srinagar on the Naseem -
Shalimar road .
</item 12>

<item 13>
Burzahom archaeological site
An interesting find of this period is of two standalone finished flat stone slabs . The carving on one is not distinct . The other stone slab is 48 -- 27
centimetres ( 19 -- 11 in ) which depicts , on one polished side , sketches of hunting scenes such as a hunter spearing ( with a Ker ) an antlered deer and
another hunter in the process of releasing an arrow , and a sketch of the movement of the Sun , at two levels . The carved figures are distinctly visible .
Agricultural practices were noted during the Periods I and II and crops grown were inferred as wheat , barley and lentil ; finding lentils established a link of
the Neolithic people with Central Asia , crossing over the Himalayas . The people who resided here were characterized as `` long headed dolichocranic '' . Two
female skulls , different from the male skulls , were also reported . The finds did not indicate of any external ethnic intrusions during the entire Neolithic
period but showed more affinity to the Harappan people . Burzahom represents the southernmost extent of what is known as Northern Neolithic culture of Asia .
</item 13>

<item 14>
Post and lintel
The trabeated system is a fundamental principle of Neolithic architecture , Ancient Indian architecture , Ancient Greek architecture and Ancient Egyptian
architecture . Other trabeated styles are the Persian , Lycian , Japanese , traditional Chinese , and ancient Chinese architecture , especially in northern
China , and nearly all the Indian styles . The traditions are represented in North and Central America by Mayan architecture , and in South America by Inca
architecture . In all or most of these traditions , certainly in Greece and India , the earliest versions developed using wood , which were later translated
into stone for larger and grander buildings . Timber framing , also using trusses , remains common for smaller buildings such as houses to the modern day . The
biggest disadvantage to a post and lintel construction is the limited weight that can be held up , and the small distances required between the posts . Ancient
Roman architecture 's development of the arch allowed for much larger structures to be constructed . The arcuated system spreads larger loads more effectively ,
and replaced the post and lintel trabeated system in most larger buildings and structures , until the introduction of steel girder beams in the industrial era .
</item 14>

<item 15>
Burzahom archaeological site
These pits were filled with ash , stones and potsherds . Some of the human skulls found here had trepanning ( bored hole ) marks . In many pits , bones of dogs
and antlered deer were found along with human skeletons . The skeletons of humans were found in the burial pits in a sitting position along with bones of
animals . Pottery finds showed better finish compared to the earlier Period I . The pots were of polished black ware , mostly handmade , in the form of a dish
with stand , a high - necked jar , and so forth . Also found was a wheel turned red ware pot which contained 950 beads made from carnelian and agate ( inferred
as items for sale ) , which was thought to belong to the later part of this period . A very impressive painted pottery ware recovered from this period was a
globular red ware pot made on a turntable ; the painting on the pot was of a wild goat of black colour with long horns and hanging ears . Another pottery item
which is of interest is a polished black ware in globular shape jar with a long neck and flaring mouth .
</item 15>

<item 16>
Stopping by Woods on a Snowy Evening
Discussion and analysis of the poem . ( hide ) Robert Frost Poems `` Acquainted with the Night '' `` After Apple - Picking '' `` Birches '' `` The Death of the
Hired Man '' `` Fire and Ice '' `` The Gift Outright '' `` Mending Wall '' `` Nothing Gold Can Stay '' `` Out , Out - '' `` The Oven Bird '' `` A Question '' ``
The Road Not Taken '' `` Stopping by Woods on a Snowy Evening '' Poetry collections A Boy 's Will North of Boston Mountain Interval New Hampshire West - Running
Brook Collected Poems of Robert Frost A Further Range A Witness Tree In the Clearing Plays A Masque of Reason Related Robert Frost Farm , New Hampshire The
Frost Place , Home and Museum Robert Frost Farm ( Ripton , Vermont ) Robert Frost Farm ( South Shaftsbury , Vermont ) Robert Frost House , Massachusetts Robert
Frost Medal Frostiana ( 1959 choral art ) Robert Frost : A Lover 's Quarrel with the World ( 1963 documentary ) Robert Frost : A Life ( 2000 biography )
Retrieved from `` https://en.wikipedia.org/w/index.
</item 16>

<item 17>
Burzahom archaeological site
The pottery found at the site were in an early stage of hand crafting , of the coarse variety , in steel - grey , dull red , brown , and buff colours with mat
prints at the bottom ; they were in the shape of bowl , vase and stem . The antiquities did not reveal any signs of burials sites . Late Kot - Diji type pots
were found belonging to Period Ib . Period II ( edit ) In the Period II , the finds excavated revealed that people had moved out from pit dwelling to structures
built at the ground level . However , the pits and its associated chambers formed the base floor of the superstructure , which was made up by filling the pits
and covering it with mud plaster , and occasionally painted in red ochre . Post-holes around the pits revealed that the superstructures were made of wood built
over compacted Karewa soil floors . This period also brought out , for the first time , the burial customs of the Neolithic people . Both human and animal
skeletons were found in deep oval shaped pits , located either below the floors of the dwelling units or in its precincts . These pits were filled with ash ,
stones and potsherds .
</item 17>

<item 18>
Burzahom archaeological site
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Burzahom archaeological site
Some iron antiquaries were also found . Preservation ( edit ) The site is maintained in the form that has been excavated , representing the natural setting of
the Neolithic people . The exposed pits and the layout are well protected . See also ( edit ) Chirand Sothi ( archaeology ) Siswal References ( edit ) Jump up ^
`` Kashmir Valley monuments cry for care '' . Jump up ^ `` ASI report says even Neolithic Kashmir had textile industry '' . ^ Jump up to : `` Excavations --
Important -- Jammu & Kashmir '' . Archaeological Survey of India . Jump up ^ `` Burzahom Archaeological site , India : Neolithic Period finds '' . Encyclopædia
Britannica . Jump up ^ Kaw 2004 , p. 43 . Jump up ^ Singh 2008 , p. 111 . ^ Jump up to : Pande , B.M. ( 13 October 1969 ) . `` Neolithic Hunting Scene on a
Stone Slab from Burzahom , Kashmir '' ( pdf ) . University of Hawaii . Jump up ^ Kaw 2004 , p.
</item 19>

<item 20>
Burzahom archaeological site
Some historians have stated that the Vedic Aryan culture extended into Kashmir , but archaeological investigation at Burzahom does not support the `` Aryans in
Kashmir '' theory The management and protection of the Burzahom site , including the buffer zones , are under the jurisdiction of the Archaeological Survey of
India and the State Department of Archaeology conforming to the Ancient Monuments and Sites Remains Act 1958 ( Amended in 2010 ) . This site was nominated on 15
April 2014 for inscription as a UNESCO World Heritage Site , and is yet to be approved . Discovery ( edit ) Pot , excavated from Burzahom with painting of a
wild goat with long horns and hanging ears . The excavation at Burzahom was carried out in both vertical ( depth wise ) and horizontal directions ; the depth
provided the stratification features while the phasing of each stratification was provided by the horizontal excavations . Four periods of continuous
occupational sequence at the site were documented over a period of 11 years of investigations from 1960 to 1971 .
</item 20>
=== END ITEM id=a7c78129ed1878a6 ===

=== ITEM id=07a0d04488a92f2f ===
Gold sentences and facts:
Sentence 0:  Although the film takes its title from an album by (and Ira Nadel's biography of) Leonard Cohen, the subject of the film is not Cohen, nor does he have any affiliation with the work.
  Fact 0.0: The film takes its title from an album by Leonard Cohen.
  Fact 0.1: Ira Nadel wrote a biography of Leonard Cohen.
  Fact 0.2: The subject of the film is not Leonard Cohen.
  Fact 0.3: The subject of the film has no affiliation with the work.
Sentence 1: Leonard Norman Cohen {'1': ", '2': ", '3': ", '4': "} (September 21, 1934 – November 7, 2016) was a Canadian singer, songwriter, musician, poet, novelist, and painter.
  Fact 1.0: Leonard Norman Cohen was born on September 21, 1934.
  Fact 1.1: Leonard Norman Cohen died on November 7, 2016.
  Fact 1.2: Leonard Norman Cohen was a Canadian singer.
  Fact 1.3: Leonard Norman Cohen was a Canadian songwriter.
  Fact 1.4: Leonard Norman Cohen was a Canadian musician.
  Fact 1.5: Leonard Norman Cohen was a Canadian poet.
  Fact 1.6: Leonard Norman Cohen was a Canadian novelist.
  Fact 1.7: Leonard Norman Cohen was a Canadian painter.

Retrieved items:
<item 1>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 1>

<item 2>
Willie and the Hand Jive
"Willie and the Hand Jive" is a song written by Johnny Otis and originally released as a single in 1958 by Johnny Otis Show, reaching #9 on the "Billboard" Hot
100 chart and #5 on the Billboard R&B chart.

 The song has a Bo Diddley beat and was partly inspired by the music sung by a chain gang Otis heard while he was touring.

 The lyrics are about a man who became famous for doing a dance with his hands, but the song has been accused of glorifying masturbation.

 It has since been covered by numerous artists, including The Strangeloves, Eric Clapton, Cliff Richard, Kim Carnes, George Thorogood and The Grateful Dead.

 Clapton's 1974 version was also released as a single and also reached the Billboard Top 40, peaking at #26.

 Thorogood's 1985 version reached #25 on the Hot Mainstream Rock Tracks chart.
</item 2>

<item 3>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 3>

<item 4>
When You Can Fly
When You Can Fly is the second studio album by Canadian country music artist Victoria Banks and her first album with record label distribution, which earned
Banks a 2010 Canadian Indie Award nomination and six nominations at the 2009 Canadian Country Music Awards including Album of the Year, Single of the Year ("The
Wheel"), Songwriter of the Year ("The Wheel"), Female Artist of the Year and Rising Star.

 The album was self-produced by Banks, also earning her a nomination for Producer of the Year.

 It was released on April 14, 2009 by On Ramp Records/EMI Canada.

 The album's first single "The Wheel," earned a 2010 Canadian Radio Music Award nomination.

 Subsequent singles included "When You Can Fly," "Kiss Me, "This Old Halo" and "Don't Leave the Leavin'."

 Music videos for "The Wheel" and "When You Can Fly" received airplay on CMT Canada.
</item 4>

<item 5>
Leonard Cohen
Leonard Norman Cohen {'1': ", '2': ", '3': ", '4': "} (September 21, 1934 – November 7, 2016) was a Canadian singer, songwriter, musician, poet, novelist, and
painter.

 His work explored religion, politics, isolation, sexuality, and personal relationships.

 Cohen was inducted into the Canadian Music Hall of Fame, the Canadian Songwriters Hall of Fame, and the Rock and Roll Hall of Fame.

 He was a Companion of the Order of Canada, the nation's highest civilian honor.

 In 2011, Cohen received one of the Prince of Asturias Awards for literature and the ninth Glenn Gould Prize.
</item 5>

<item 6>
Various Positions Tour
The Various Positions Tour was a concert tour by Leonard Cohen, in support of his album "Various Positions", released in 1984 (Canada) and 1985 in Europe and
the United States.
</item 6>

<item 7>
Of Montreal
of Montreal is an American experimental pop band from Athens, Georgia.

 It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and a woman "of Montreal."

 The band is identified as part of the Elephant 6 collective.

 Throughout its existence, of Montreal's musical style has evolved considerably and drawn inspiration from numerous 1960s psychedelic pop acts.
</item 7>

<item 8>
Richard Pleasance
Richard Arnold Pleasance is an Australian rock musician and producer.

 He was a founding member of Boom Crash Opera on guitar, bass guitar, vocals and as a songwriter in 1985; they released three albums before Pleasance left in
1992.

 Their hit Australian Recording Industry Association (ARIA) singles, "Great Wall" (No. 5, 1986) and "Onion Skin" (No. 11, 1989) were co-written by Pleasance,
who also co-produced their second album, "These Here Are Crazy Times" (No. 10, 1989).

 His debut solo release, "Galleon" received four nominations at the ARIA Music Awards for 1992.

 Pleasance composed the theme music for Australian television series, "SeaChange" (1998–2001), for 2006 feature film "Kenny" and more recently he composed the
theme music for the prison drama series "Wentworth".

 Pleasance is married to Michelle and, as from May 2009, he was living in Hepburn Springs, Victoria where he has a recording studio.
</item 8>

<item 9>
Turning Point (UK band)
Turning Point were a late 1970s fusion band from the UK.

 The band was formed by Jeff Clyne (bass) and Brian Miller (keyboards), who had previously played together in Isotope, and Pepi Lemer (wordless vocals).

 Also in the band were David Tidball (saxes), Phil Todd (saxes) and Paul Robinson (drums).

 They recorded two albums: "Creatures of the Night" (1977) and "Silent Promise" (1978), both on the Gull label.
</item 9>

<item 10>
Various Positions (film)
Various Positions is a 2002 film by Vancouver, BC, lawyer and filmmaker Ori Kowarsky, starring Carly Pope and Tygh Runyan.

 "Various Positions" won the 2002 Prix de Montréal at the Montreal World Film Festival.

 Although the film takes its title from an album by (and Ira Nadel's biography of) Leonard Cohen, the subject of the film is not Cohen, nor does he have any
affiliation with the work.
</item 10>

<item 11>
Love Can't Wait (Nick Carter song)
"Love Can't Wait" is a song by American singer-songwriter Nick Carter, released as the lead Canadian single from his second studio album, "I'm Taking Off".

 The single was released on June 21, 2011.

 The song only appears on the Canadian version of the album, and has not been released in any other territories.

 The music video for the song features Carter performing the song with the backdrop of a motorway system.

 The music video also featured Canadian pop star Shawn Desman, who co-wrote the song.

 The single peaked at #2 on the Canadian Singles Chart, based entirely on download sales.

 Carter ran a competition for amateur mixers to remix the track, with the winning remixer earning $1500 and their remix appearing on Carter's remix album, "I'm
Taking Off: Relaunched and Remixed".
</item 11>

<item 12>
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
</item 12>

<item 13>
List of songs recorded by Motion City Soundtrack
American rock band Motion City Soundtrack recorded songs for six studio albums, various soundtracks, compilations, and non-album singles.

 The majority of the group's original material was written by vocalist and guitarist Justin Pierre.

 The band also recorded cover versions of other artists' songs at various points throughout their career, including by the Beatles, Limbeck, the Police, R.E.M.,
the Rentals, Rilo Kiley, Trampled by Turtles, and the Weakerthans.

 In all, the group recorded 107 songs, nine of which were covers.
</item 13>

<item 14>
For Those Who Think Young (album)
For Those Who Think Young, appearing on the album cover as (for those who think young) and originally to be entitled for those who think jung, was the third
album by Canadian new wave band Rough Trade; it was released in 1981 (True North TN-48 in Canada; Boardwalk NB-33261-1, US; Big Time, UK; CBS 85385, The
Netherlands).

 It climbed to #9 in Canada on the "RPM" Top 50 Albums Chart on November 7, 1981 (putting it at #1 on the CANCON Chart listing), and held the position for three
weeks, dropping out of the Top 50 after sixteen weeks on February 6 of the following year.

 It was certified gold in Canada by the CRIA on November 1, 1981.

 The single "All Touch" gave the band its biggest commercial success, reaching #12 in Canada on the "RPM" Top 50 Singles Chart (#2 on the CANCON Chart) and #58
on the U.S. ""Billboard" Hot 100".
</item 14>

<item 15>
Daddy's Hands (band)
Daddy's Hands was a Canadian experimental rock band formed in Victoria, British Columbia, Canada, by singer/guitarist Dave Wenger, bassist Emily Bauslaugh,
drummer Jonah Fortune, and saxophonist Jonathan Pollard.

 Dave Wenger and Emily Bauslaugh had been involved in the British Columbian hardcore/emo scene before forming the band, being in bands M Blanket and Ache Hour
Credo, and the band Floragore respectively.

 Daddy's Hands has released two demo tapes, one EP and two full-length albums.

 The band gigged extensively in the 90s, even playing a radio show with Nardwuar.

 Despite achieving little commercial success, the band has been referred to as highly influential in the West Coast music scene.

 Lead singer Wenger, highly regarded by some critics, has been referred to as Montreal's Peter Laughner.
</item 15>

<item 16>
The Cold Nose
The Cold Nose is the debut album by Department of Eagles.

 It has been reissued twice.

 It was originally released in the US as The Whitey On The Moon UK LP on Isota Records on October 21, 2003, and reissued in the UK as The Cold Nose on Melodic
Records on January 8, 2008.

 The American Dust October 7, 2008 US reissue contains four bonus tracks.

 The album is sample-heavy and multilayered.

 The second track, "Sailing By Night," contains a sample of the song "Meetings Along The Edge" from the Philip Glass and Ravi Shankar project "Passages", as
well as a sample from the Yellow Magic Orchestra track, Rydeen.

 The third track "Noam Chomsky Spring Break 2002" samples the Regina Spektor song "Prisoners".

 It also samples Astor Piazzolla's composition "Oblivion" in the opening and closing sequences.
</item 16>

<item 17>
New World Man
"New World Man" is a track from the 1982 album "Signals" by Canadian rock band Rush.

 The song was the last and quickest composed song on the album, stemming from a suggestion by then-Rush producer Terry Brown to even out the lengths of the two
sides of the cassette version.

 It went to #1 (on the "RPM" national singles chart) in Canada, where it remained for two weeks in October 1982.

 Less successful in the United States, it nonetheless remains Rush's only American Top 40 hit, peaking at #21 on the "Billboard" singles chart for three weeks
in October and November 1982.

 It also topped the "Billboard" Top Tracks chart for two weeks (their first single to do so).

 "New World Man" also reached #42 in the UK; a remixed version released as a double A-side with "Countdown" later reached #36 in the UK in early 1983.
</item 17>

<item 18>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 18>

<item 19>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 19>

<item 20>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 20>
=== END ITEM id=07a0d04488a92f2f ===

=== ITEM id=e22e1cf2adcc5f52 ===
Gold sentences and facts:
Sentence 0: ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night Countdown served by Applebee 's .
  Fact 0.0: ESPN Monday Night Football is abbreviated as MNF.
  Fact 0.1: ESPN Monday Night Football is also known as ESPN Monday Night Football on ABC for rare live special broadcast.
  Fact 0.2: ESPN Monday Night Football is a live television broadcast of weekly National Football League (NFL) games.
  Fact 0.3: ESPN Monday Night Football airs on ESPN in the United States.
  Fact 0.4: From 1970 to 2005, Monday Night Football aired on sister broadcast network ABC.
  Fact 0.5: Monday Night Football is one of the longest-running prime time programs ever on commercial network television.
  Fact 0.6: Monday Night Football is, along with Hallmark Hall of Fame and the Walt Disney anthology television series, one of the longest-running prime time programs ever on commercial network television.
  Fact 0.7: Monday Night Football is one of the highest-rated programs, particularly among male viewers.
  Fact 0.8: Monday Night Football is preceded on air by Monday Night Countdown.
  Fact 0.9: Monday Night Countdown is served by Applebee's.
Sentence 1: ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986 ) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011 -- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 -- present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown External links Website espn.go.com/nfl/mnf
  Fact 1.0: ESPN Monday Night Football has the genre NFL game telecasts.
  Fact 1.1: ESPN Monday Night Football was created by Roone Arledge.
  Fact 1.2: Chet Forte directed ESPN Monday Night Football from 1970 to 1986.
  Fact 1.3: Larry Kamm directed ESPN Monday Night Football in 1987.
  Fact 1.4: Craig Janoff directed ESPN Monday Night Football from 1988 to 1999.
  Fact 1.5: Drew Esocoff directed ESPN Monday Night Football from 2000 to 2005.
  Fact 1.6: Chip Dean has directed ESPN Monday Night Football from 2006 to the present.
  Fact 1.7: The commentators of ESPN Monday Night Football are Sean McDonough and Lisa Salters.
  Fact 1.8: The studio hosts of ESPN Monday Night Football are Suzy Kolber, Steve Young, Randy Moss, Matt Hasselbeck and Charles Woodson.
  Fact 1.9: The opening theme 'Score' by Bob's Band was used from 1970 to 1975.
  Fact 1.10: The opening theme 'All My Rowdy Friends Are Here on Monday Night' by Hank Williams, Jr. was used from 1989 to 2011 and again from 2017 to the present.
  Fact 1.11: The opening theme 'Heavy Action' by Johnny Pearson was used from 1976 to 1988 and from 2011 to 2016.
  Fact 1.12: 'Heavy Action' was used as the secondary theme from 1989 to 2011 and again from 2017 to the present.
  Fact 1.13: The country of origin of ESPN Monday Night Football is the United States.
  Fact 1.14: The original language of ESPN Monday Night Football is English.
  Fact 1.15: ESPN Monday Night Football has had 47 NFL seasons.
  Fact 1.16: ESPN Monday Night Football has had 718 games as episodes.
  Fact 1.17: Norby Williamson has been executive producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.18: Roger Lewin and Jay Rothman were producers of ESPN Monday Night Football.
  Fact 1.19: Suzy Kolber is an uncredited producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.20: ESPN Monday Night Football game telecasts are located at various NFL stadiums.
  Fact 1.21: ESPN Monday Night Football studio segments are produced at ESPN Center in Bristol, Connecticut.
  Fact 1.22: ESPN Monday Night Football uses a multi-camera setup.
  Fact 1.23: ESPN Monday Night Football has a running time of 3 to 4 hours.
  Fact 1.24: The National Football League is a production company of ESPN Monday Night Football.
  Fact 1.25: ABC Sports was a production company of ESPN Monday Night Football from 1970 to 2005.
  Fact 1.26: ESPN was a production company of ESPN Monday Night Football from 2006 to the present.
  Fact 1.27: The original network of ESPN Monday Night Football was ABC from 1970 to 2005.
  Fact 1.28: The original network of ESPN Monday Night Football is ESPN from 2006 to the present.
  Fact 1.29: ESPN Monday Night Football was broadcast in 480i (SDTV) picture format from 1970 to 2010.
  Fact 1.30: ESPN Monday Night Football was broadcast in 480i (16:9 SDTV) picture format from 2011 to the present.
  Fact 1.31: ESPN Monday Night Football was broadcast in 720p (HDTV) picture format from 2011 to the present.
  Fact 1.32: ESPN Monday Night Football originally released on September 21, 1970.
  Fact 1.33: ESPN Monday Night Football has been released from September 21, 1970 to the present.
  Fact 1.34: The related show of ESPN Monday Night Football is Monday Night Countdown.
  Fact 1.35: The website of ESPN Monday Night Football is espn.go.com/nfl/mnf.

Retrieved items:
<item 1>
Monday Night Football
1987 -- 2005 ) NFL Draft NFL on ABC Sports Football Sunday on ESPN Radio Studio programs The Blitz Monday Night Countdown NFL Matchup NFL Primetime Sunday NFL
Countdown NFL Live NFL Insiders Other football programs Arena Football League on ESPN CFL on TSN ESPN College Football USFL on ESPN Related articles History of
Monday Night Football NFL on television ( history ) Commentators Sean McDonough Play - by - play TBA Color commentary Lisa Salters Sideline reporter Former
commentators Bonnie Bernstein Mike Ditka Jon Gruden Ron Jaworski Suzy Kolber Tony Kornheiser Michele Tafoya Joe Theismann Mike Tirico Dick Vermeil Steve Young
Lore televised by ESPN ESPN takes over MNF 2005 Saints -- Giants / Cowboys -- Redskins Doubleheader 2006 Bears -- Cardinals Comeback Fail Mary Sunday Night
Football era American Bowl ( 1990 - 2005 ) Fútbol Americano Pro Bowls broadcast on ESPN 1988 1990 1991 1992 1994 2005 2006 2015 2016 2017 2018 Music Edd
Kalehoff Johnny Pearson Hank Williams , Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy
</item 1>

<item 2>
Monday Night Football
The San Francisco 49ers won their record 48th Monday Night game with a 28 -- 0 win over the Los Angeles Rams on September 12 , 2016 . The most common Monday
Night Football pairings are Broncos vs. Raiders ( 17 match - ups as of 2013 ) and Cowboys vs. Redskins ( met for a 17th time in 2015 ) . The defunct Candlestick
Park in San Francisco currently holds the record for hosting the most Monday Night Football games , including its 36th and final Monday night game on December
23 , 2013 . Among the active stadiums following the conclusion of the 2013 season , Miami Gardens , Florida 's Hard Rock Stadium has hosted the most games with
32 . As entertainment ( edit ) Monday Night Football has continued to provide as much entertainment as sports throughout its run . In addition to the extra
cameras , the program has also pioneered technological broadcast innovations , such as the use of enhanced slow motion replays and computerized graphics .
</item 2>

<item 3>
Monday Night Football
Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy Action '' `` Start Me Up '' `` The Party 's Over '' Yearly results Monday night NFL
games prior to 1970 1970 -- 1989 1990 -- 2009 2010 -- present National Football League on television and radio Broadcast partners ABC ( AFL ) CBS Fox NBC
Defunct networks DuMont Sports Network Monday Night Football History Monday Night Countdown Results Games prior to 1970 1970 -- 1989 1990 -- 2009 2010 --
present Sunday Night Football ESPN NBC TNT Results ESPN NBC TNT Pregame TV programs The NFL Today CBS Fox NFL Sunday ESPN Sunday NFL Countdown Monday Night
Countdown NBC The NFL on NBC pregame show Football Night in America NFL Network List of programs NFL AM NFL Classics NFL GameDay NFL Replay NFL Total Access The
Timeline Thursday Night Football Results ( 2006 -- present ) 2007 New England Patriots -- New York Giants game Miracle in Motown NFL Films TV programs Football
Follies A Football Life Full Color Football Hard Knocks Inside the NFL NFL Dream Season NFL Films Game of the Week NFL 's Greatest Games NFL Matchup NFL Top 10
NFL Top 100 Other
</item 3>

<item 4>
A broad index of NFL television history, centered on Monday Night Football and Sunday Night Football. It lists related networks and programs, commentators,
theme music, championship and postseason broadcasts, notable games and controversies, league history and administration, and affiliated broadcasts such as
college football, the AFL, USFL, and international competitions. It also references team home-game telecasts, documentaries, a video game, and TV ratings.
</item 4>

<item 5>
Monday Night Football (MNF) is ESPN’s weekly live NFL broadcast, airing on ABC from 1970–2005 and occasionally simulcast there for special broadcasts. A
long-running, highly rated primetime program, it is preceded by Monday Night Countdown and distributed internationally in multiple languages and markets. Local
over-the-air stations also carry games under NFL policy. ESPN’s 2011 deal extended rights through 2021 and added streaming, international, highlights, and
potential playoff rights. ESPN held exclusive
</item 5>

<item 6>
Monday Night Football
go.com/nfl/mnf ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live
television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network
ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time
programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night
Countdown served by Applebee 's . Monday Night Football is also broadcast in Canada on TSN and RDS , and in most of Europe . On September 7 , 2013 , the NFL
announced that British Eurosport would show Monday Night Football games live in the United Kingdom for the 2013 and 2014 seasons . The telecasts are also seen
in most of Australia on ESPN Australia , in Portugal on SportTV 3 and SportTV HD and on TV 2 Sport in Denmark , and in some other regions of the world outside
the U.S.
</item 6>

<item 7>
Monday Night Football
September 7 , 2013 . Retrieved September 7 , 2013 . Jump up ^ Leonard Shapiro ; Mark Maske ( April 19 , 2005 ) . `` ' Monday Night Football ' Changes the
Channel '' . The Washington Post . The Washington Post Company . p . A1 . Jump up ^ `` Updated : ESPN Kicks Off New Eight - Year , $14 Billion NFL Deal '' .
Multichannel News . NewBay Media . September 8 , 2011 . Jump up ^ Claire Atkinson ( September 10 , 2011 ) . `` Cable operators rip ESPN 's $15 B rights deal
with NFL '' . New York Post . News Corp . Retrieved September 11 , 2011 . Jump up ^ `` What to Look For -- A Look Back ( Week 5 ) '' ( PDF ) . National Football
League . December 23 , 2013 . Archived ( PDF ) from the original on December 24 , 2013 . Retrieved April 1 , 2014 .
</item 7>

<item 8>
Monday Night Football
However , the forecasting abilities of the NFL 's scheduling officials have exhibited uncanny proficiency . Many MNF games occurring later in the season feature
at least one team that is either headed to the playoffs or must win the MNF game to clinch a playoff spot . The problem of having a national spotlight game
which during the season 's most critical weeks late in the year probably would not show the most important game of the week was long known by the league and
network . As a result of this , the NFL wished to move the `` Game of the Week '' idea to Sunday nights as to make flex scheduling possible . This was a move
which would ultimately mean the end of Monday Night Football on ABC ( cable games are protected from the NFL 's flexible scheduling rule adopted for the 2006 --
07 season ; the new rule applies only to CBS , Fox , and NBC 's Sunday night games ) . The league currently has no interest in expanding flexible scheduling to
include Monday Night Football , citing the logistical issues of moving games back and forth between Sundays and Mondays . Franchises with the most appearances (
edit ) The franchise with the most Monday night appearances is the Miami Dolphins .
</item 8>

<item 9>
Monday Night Football
As of 2008 , Westwood One was no longer controlled by CBS , but the network retained its NFL broadcast rights . In 2011 , Westwood One was purchased by Dial
Global . Then in 2014 , Dial Global , including Westwood One , was acquired by Cumulus Media . The Spanish - language broadcast is carried on ESPN Deportes
Radio . Nielsen ratings ( edit ) This article needs to be updated . Please update this article to reflect recent events or newly available information . (
December 2016 ) The highest - rated Monday Night Football telecast on ABC was the Miami Dolphins ' victory over the previously undefeated Chicago Bears on
December 2 , 1985 , which drew a national Nielsen rating of 29.6 and a share of 46 . ABC 's lowest - rated MNF game was the St. Louis Rams ' defeat of the Tampa
Bay Buccaneers on October 18 , 2004 , which drew a 7.7 rating . During the 1995 -- 1996 television season , Monday Night Football averaged a 17.1 household
rating . Its main competitor , Murphy Brown on CBS , averaged a 12.3 rating .
</item 9>

<item 10>
Monday Night Football
Giants 20 , St. Louis 20 ( OT ) -- October 24 , 1983 Scheduling on local stations ( edit ) From 1970 to 1997 , ABC 's Monday Night Football coverage began at 9
: 00 p.m. Eastern Time , with game kickoff typically occurring at seven minutes past the hour . Coverage was moved one hour earlier to 8 : 00 p.m. Eastern Time
in 1998 , with a pre-game show titled Monday Night Blast , hosted by Chris Berman from the ESPN Zone restaurant in Baltimore preceding the start of the game at
8 : 20 p.m. This was done mainly to address ABC 's inability to find a suitable 8 : 00 p.m. lead - in program for MNF since MacGyver ended its run in 1992 ( not
even two other series from MacGyver 's production company Paramount Television -- The Young Indiana Jones Chronicles and The Marshal -- saw success , despite
the former 's ties to Paramount 's Indiana Jones film series ) , and to allow stations to start their late local newscasts nearer to their regular times .
</item 10>

<item 11>
A collection of sources on Monday Night Football, including historical broadcast intros, graphics, ratings, and audience records. It also cites coverage of
Spanish-language broadcasts of Monday Night Football and Super Bowl 50, with articles from outlets such as the Associated Press, ESPN, Los Angeles Times,
Variety, and NFL.com.
</item 11>

<item 12>
Monday Night Football
In 2016 , for the opening week Monday night game ( the second in a doubleheader ) between the Los Angeles Rams and San Francisco 49ers , the ABC - owned
stations in both markets ( KABC - TV and KGO - TV ) would broadcast World News Tonight and DWTS in their live Eastern Time Zone slots , thus airing at 3 : 30
and 5pm PT respectively . Commentators ( edit ) Main article : List of Monday Night Football commentators Foreign - language versions ( edit ) Spanish version (
edit ) Since 2006 , a Spanish - language telecast is also broadcast on ESPN Deportes , the Spanish version of ESPN and on ESPN Latin América featuring NBA and
NFL play - by - play announcer Álvaro Martín , Super Bowl winner Raul Allegre as color commentator and John Sutcliffe as the field reporter . This is the same
crew of La NFL Dominical , the Spanish version of ESPN Sunday Night Football , until 2005 . The announcers of the second game of the 2006 doubleheader were
Eduardo Varela ( play - by - play ) , Robert Abramowitz ( color ) and Georgina Ruiz Sandoval ( field reporter ) .
</item 12>

<item 13>
Monday Night Football
wordpress \. com \ b on the global blacklist ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986
) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa
Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My
Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011
-- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of
seasons 47 ( NFL seasons ) No.
</item 13>

<item 14>
Monday Night Football
The Kansas City Chiefs defeated the Houston Texans 30 -- 0 . The ESPN / ABC simulcast continued for the 2016 season as well . Pro Bowl ( edit ) ABC televised
the Pro Bowl from 1975 to 1987 , and again from 1995 to 2003 . As part of their 2011 rights agreement , ESPN was given the exclusive rights to the Pro Bowl from
2015 through 2022 . Starting in 2018 , it will be simulcast on ABC . See also ( edit ) NFL on CBS Fox NFL NBC Sunday Night Football Monday night games before
1970 Monday Night Mayhem , a 2002 television film about the origin of Monday Night Football Footnotes ( edit ) Jump up ^ Does not include the game on December 3
, 1978 , which occurred on a Sunday , but was televised by ABC 's Monday Night Football television crew . References ( edit ) Jump up ^ `` British Eurosport to
air NFL 's Monday Night Football in UK '' . NFL UK . September 7 , 2013 . Retrieved September 7 , 2013 .
</item 14>

<item 15>
Monday Night Football
The layout is standard , with teams on the background of their color , with timeout indicators also displaying in team colors . Experimentally , the score bar
`` auto - hides '' itself during plays , though it is shown permanently during the final two minutes of each half and , if necessary , overtime . This is also
the first time that ESPN has used the full 16 : 9 frame for its NFL graphics . Scoring records ( edit ) See also : List of Monday Night Football results ( 1970
-- 89 ) , List of Monday Night Football results ( 1990 -- 2009 ) , and List of Monday Night Football results ( 2010 -- present ) Most points 59 -- Philadelphia
Eagles , November 15 , 2010 vs. Washington Redskins 55 -- Indianapolis Colts , October 31 , 1988 vs. Denver Broncos 52 -- San Francisco 49ers , December 23 ,
1991 vs. Chicago Bears 52 -- San Diego Chargers , December 20 , 1982 vs. Cincinnati Bengals 51 -- New Orleans Saints , November 24 , 2008 vs.
</item 15>

<item 16>
Monday Night Football
of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin
Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio
segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 --
present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 --
present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown
External links Website espn.go.
</item 16>

<item 17>
Monday Night Football
Monday Night Football - Wikipedia Monday Night Football Jump to : navigation , search For other uses , see Monday Night Football ( disambiguation ) . `` NFL on
ESPN '' redirects here . For the program aired between 1987 and 2005 , see ESPN Sunday Night Football . An automated process has detected links on this page on
the local or global blacklist . If the links are appropriate you may request whitelisting by following these instructions ; otherwise consider removing or
replacing them with more appropriate links . ( To hide this tag , set the `` invisible '' field to `` true '' ) List of blacklisted links : ( show )
http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \. com \ b on the global blacklist
https://web.archive.org/web/20131224083130/http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \.
</item 17>

<item 18>
Monday Night Football
From 2003 to 2005 , one game was played on Thursday and another Monday under the Monday Night Football banner . Starting in 2006 , when the series moved to
cable , two games are played on the opening Monday night to capitalize on fan interest during `` NFL Kickoff Weekend '' . Monday night games early in the season
are often highly anticipated since records are new , teams usually are showcasing fresh talent and potential , and storylines coming into the season are often
played out as fans try to see if these hyped teams are up to form . Since no one knows during the first month of the season if a team is indeed good , or will
rebound from a difficult start , interest is usually high for the first few weeks of the MNF season . Since the MNF schedule is set in April and can not be
changed , the league and network can not guarantee a late season matchup will have any significance or be highly anticipated .
</item 18>

<item 19>
*Monday Night Football* is ESPN’s long-running NFL game telecast, created by Roone Arledge and presented in English in the United States. The excerpt lists 47
NFL seasons and 730 games after 45 seasons. Current commentators are Sean McDonough and Lisa Salters; studio hosts include Suzy Kolber and former players. Its
theme music has included “Heavy Action” and Hank Williams Jr.’s “All My Rowdy Friends Are Here on Monday Night.” No game is scheduled on
</item 19>

<item 20>
Monday Night Football
6 2016 summary 2.2. 7 2017 summary 3 Theme music 4 Digital on - screen graphics 4.1 1997 -- 2005 4.2 2006 -- present 5 Scoring records 6 Scheduling on local
stations 7 Commentators 8 Foreign - language versions 8.1 Spanish version 8.2 Portuguese version 9 Radio broadcasts 10 Nielsen ratings 11 Additional NFL game
rights 11.1 Playoff games 11.2 Pro Bowl 12 See also 13 Footnotes 14 References 15 Further reading 16 External links Overview ( edit ) This section needs
expansion . You can help by adding to it . ( November 2010 ) See also : History of Monday Night Football After 45 seasons , there now have been a total of 730
games televised by the Monday Night Football franchise . Scheduling problems ( edit ) To avoid any scheduling unfairness where , just before the first playoff
game , a team may have five days off and others six , there is no Monday night game during the final week of the regular season .
</item 20>
=== END ITEM id=e22e1cf2adcc5f52 ===
