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

=== ITEM id=7ece04281bb50a68 ===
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
The unearthed Antiquities ( of art , architecture , customs and rituals ) indicate that the prehistoric people of the Burzahom established contact with Central
Asia and South West Asia and also had links to the Gangetic plains and peninsular India . The interaction of local and foreign influences is demonstrated by the
art , architecture , customs , rituals and language demonstrated by some engravings on pottery and other artifacts . Some historians have stated that the Vedic
Aryan culture extended into Kashmir , but archaeological investigation at Burzahom does not support the theory . Contents ( hide ) 1 Location 2 History 3
Discovery 3.1 Period I 3.2 Period II 3.3 Period III 3.4 Period IV 4 Preservation 5 See also 6 References 7 Bibliography Location ( edit ) The Burzahom site is a
prehistoric settlement in the village of the same name in the Srinagar District . It is 16 kilometres ( 9.9 mi ) to the northeast of Srinagar on the Naseem -
Shalimar road .
</item 1>

<item 2>
Roman beds used mattresses stuffed with reeds, hay, or wool; feathers appeared later as luxury became fashionable. Small cushions supported the head and
sometimes back. High bedsteads, often for two, had steps, raised headboards, and rear rails. Wealthy owners used costly purple, gold-embroidered counterpanes
and floor-length hangings; frames could be bronze inlaid with silver, or even solid silver. Pompeian homes also had bed niches, possibly screened by curtains
</item 2>

<item 3>
Burzahom archaeological site
An interesting find of this period is of two standalone finished flat stone slabs . The carving on one is not distinct . The other stone slab is 48 -- 27
centimetres ( 19 -- 11 in ) which depicts , on one polished side , sketches of hunting scenes such as a hunter spearing ( with a Ker ) an antlered deer and
another hunter in the process of releasing an arrow , and a sketch of the movement of the Sun , at two levels . The carved figures are distinctly visible .
Agricultural practices were noted during the Periods I and II and crops grown were inferred as wheat , barley and lentil ; finding lentils established a link of
the Neolithic people with Central Asia , crossing over the Himalayas . The people who resided here were characterized as `` long headed dolichocranic '' . Two
female skulls , different from the male skulls , were also reported . The finds did not indicate of any external ethnic intrusions during the entire Neolithic
period but showed more affinity to the Harappan people . Burzahom represents the southernmost extent of what is known as Northern Neolithic culture of Asia .
</item 3>

<item 4>
Burzahom archaeological site
Burzahom Archaeological site - wikipedia Burzahom Archaeological site Jump to : navigation , search Burzahom archaeological site برزۂہوم A pot excavated from
Burzahom Shown within India Location Srinagar , Jammu and Kashmir Coordinates 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900
Coordinates : 34 ° 10 ′ N 73 ° 54 ′ E ﻿ / ﻿ 34.167 ° N 73.900 ° E ﻿ / 34.167 ; 73.900 Type Pre-historic Settlement History Periods Neolithic , Megalithic and
early Historic period . Site notes Excavation dates 1939 and from 1960 to 1971 Archaeologists de Terra and Patersonof Yale - Cambridge Expedition in 1939 and
T.N.
</item 4>

<item 5>
Burzahom, meaning “birch,” is a prehistoric settlement 16 km northeast of Srinagar, on a former lake bed at 1,800 m. Excavated in 1936 and 1960–71, it is
India’s northernmost excavated Neolithic site. Four occupation phases span roughly 3000–1000 BC: aceramic and ceramic Neolithic, Megalithic, and early historic.
Finds document a shift from pit dwellings
</item 5>

<item 6>
Brunelleschi’s Florence Cathedral dome used herringbone brickwork to transfer the weight of newly laid bricks to vertical ribs while mortar was wet. The thick
inner dome could eventually contain stabilizing horizontal rings. The thin outer dome could not, so its corners were thickened at nine levels to form masonry
rings, visible between the domes. It resisted hoop stress through attachment to the inner dome, without embedded chains.
</item 6>

<item 7>
Burzahom archaeological site
Khazanchi and his team of ASI from 1960 and 1971 The Burzahom archaeological site is located in the Kashmir Valley of the Indian state of Jammu and Kashmir .
Archaeological excavations have revealed four phases of cultural significance between 3000 BC and 1000 BC . Periods I and II represent the Neolithic era ;
Period IlI the Megalithic era ( of massive stone menhirs and wheel turned red pottery ) ; and Period IV relates to the early Historical Period ( Post-megalithic
period ) . The findings , recorded in stratified cultural deposits representing prehistoric human activity in Kashmir , are based on detailed investigations
that cover all aspects of the physical evidence of the site , including the ancient flora and fauna . The Burzahom site revealed the transition from the
subterranean and ground level housing features of the Neolithic people to the mudbrick structures of the Megalithic people . The large cache of tools and
implements made of bone and stone found at the site shows that the inhabitants were hunting and farming .
</item 7>

<item 8>
Burzahom archaeological site
Period III ( edit ) Some Megalithic Period Menhirs are next to Neolithic pits , suggesting a gradual transition between the two phases . The Menhirs , boulders
formed due the varying temperatures , were brought down from the hills with great effort by the people and installed to mark notable events of the community .
These are rough in shape , huge and of considerable weight and height , and are `` free - standing '' . Craftsmanship was superior during this period with finds
of wheel made durable hard red ware , copper objects , and tools made of bone and stone . Structures made of rubble were also found . Finds of a few copper
arrowheads indicated knowledge of metallurgy . Period IV ( edit ) Period IV ( dated to the 3rd -- 4th century AD ) , the last phase of human occupation at
Burzahom , was related to the early Historical Period . The structures built were superior compared to the earlier period , and were made from mud - bricks .
Pottery was also superior , of red ware type with slips and wheel turned . Some iron antiquaries were also found .
</item 8>

<item 9>
Burzahom archaeological site
Thomson Paterson . The Frontier Circle of the Archaeological Survey of India made detailed investigations of the site between 1960 and 1971 ; these were carried
out by T.N. Khazanchi and his associates . The extensive excavations done at this site , unearthing stratified cultural deposits , were the first of their type
in Kashmir . In 1944 , Mortimer Wheeler , Director General of the Archaeological Survey of India had conducted the first stratified archaeological excavations
on the lines of geological model at other sites . Based on a similar model the Burzahom site has been named as the Northern Neolithic Culture in view of its
distinctive structural features with profusion of tools made of bones and stones and tools representing the ritualistic practices . Gufkral represents another
related site in the area , near the town of Tral . Also , Hariparigam , and Awantipura , in the same area , are related . Skeletal remains of Neolithic people
found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
</item 9>

<item 10>
Early beds were piles of straw, leaves, skins, or other natural materials; raising them off the ground helped avoid drafts, dirt, and pests. Bedding from about
3600 BC was found in South Africa, and raised stone beds from 3200–2200 BC in Scotland. Egyptians used elevated beds with steps, pillows, and curtains. Romans
had distinct beds for sleeping, marriage, dining, studying, and carrying the dead. Medieval Europeans used floor bedding or benches with mattresses stuffed with
</item 10>

<item 11>
Burzahom archaeological site
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 11>

<item 12>
Macedonia (ancient kingdom)
At Vergina , the ruins of three large banquet halls with marble - tiled floors ( covered in the debris of roof tiles ) with floor plan dimensions measuring
roughly 16.7 x 17.6 m ( 54.8 x 57.7 ft ) demonstrate perhaps the earliest examples of monumental triangular roof trusses , if dated before the reign of
Antigonus II Gonatas or even the onset of the Hellenistic period . Later Macedonian architecture also featured arches and vaults . The palaces of both Vergina
and Demetrias had walls made of sundried bricks , while the latter palace had four corner towers around a central courtyard in the manner of a fortified
residence fit for a king or at least a military governor . Macedonian rulers also sponsored works of architecture outside of Macedonia proper . For instance ,
following his victory at the Battle of Chaeronea ( 338 BC ) , Philip II raised a round memorial building at Olympia known as the Philippeion , decorated inside
with statues depicting him , his parents Amyntas III of Macedon and Eurydice I of Macedon , his wife Olympias , and his son Alexander the Great .
</item 12>

<item 13>
Burzahom archaeological site
Some iron antiquaries were also found . Preservation ( edit ) The site is maintained in the form that has been excavated , representing the natural setting of
the Neolithic people . The exposed pits and the layout are well protected . See also ( edit ) Chirand Sothi ( archaeology ) Siswal References ( edit ) Jump up ^
`` Kashmir Valley monuments cry for care '' . Jump up ^ `` ASI report says even Neolithic Kashmir had textile industry '' . ^ Jump up to : `` Excavations --
Important -- Jammu & Kashmir '' . Archaeological Survey of India . Jump up ^ `` Burzahom Archaeological site , India : Neolithic Period finds '' . Encyclopædia
Britannica . Jump up ^ Kaw 2004 , p. 43 . Jump up ^ Singh 2008 , p. 111 . ^ Jump up to : Pande , B.M. ( 13 October 1969 ) . `` Neolithic Hunting Scene on a
Stone Slab from Burzahom , Kashmir '' ( pdf ) . University of Hawaii . Jump up ^ Kaw 2004 , p.
</item 13>

<item 14>
Burzahom archaeological site
The burial practices and type of tools recovered from the site were inferred as having close resemblance to those found in the North Chinese Neolithic culture .
Period I ( edit ) The remarkable find during this period was of pits which were inferred as dwelling units ; these were in circular or oval shape dug in compact
natural Karewa soil formation . Some of the deep pits had steps and ladder access to the bottom level . In some of the pits the stratification revealed ash and
charcoal layers , which denoted human occupancy . Post holes on the sides of pits at the surface level denoted the presence of superstructures covered with
thatch made of birch . Shallow pits of circular shape of 60 -- 91 centimetres ( 24 -- 36 in ) diameter adjoining the housing pits were found to contain bones of
animals and also tools made of bones ( of antlers used for making tools ) and stones ( harpoons , needles with or without eyes , awls ) . Carbon dating
established that the Neolithic culture of this site was traceable to the 3rd millennium BC , the earliest occupation at the site was dated to before 2,357 BC .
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
The text is mostly Wikipedia footer material associated with the Burzahom archaeological site page. It lists language links and says the page was last edited on
17 April 2018. Text is under the Creative Commons Attribution-ShareAlike License; site use is subject to its Terms of Use and Privacy Policy. Wikipedia is a
Wikimedia Foundation registered trademark.
</item 16>

<item 17>
Burzahom archaeological site
The elevation of the site is 1,800 metres ( 5,900 ft ) above sea - level . It is the northernmost excavated Neolithic site of India . The site is on an ancient
Pleistocene lake bed . The location is in a high terrace which is part of the floodplain of the Jhelum river and has Karewa soil ( clay ) formation . The site
has a commanding view of the Dal lake which is about 2 kilometres ( 1.2 mi ) away . In the Kashmiri language ' Burzahom ' means `` birch '' , a tree species (
that generally grows in the elevation range of 3,000 to 4,200 metres ( 9,800 to 13,800 ft ) in the Himalayas ) , which is found in the excavated housing area in
the form of roofing material , and thus confirming the existence of the tree even in the pre-historic Neolithic times . History ( edit ) The first excavation at
the Burzahom site was a limited exercise in 1936 , carried out by the Yale -- Cambridge Expedition headed by Helmut de Terra and Dr.
</item 17>

<item 18>
Burzahom archaeological site
These are : Periods I and II of the Neolithic ( Period I is called aceramic and Period II is called ceramic ) origin , particularly characterized by dwelling
pits ( the largest measuring 2.74 metres ( 9 ft 0 in ) at the top to 4.75 metres ( 15.6 ft ) at the base at a depth of 3.95 metres ( 13.0 ft ) ) ; Period III of
the Megalithic sequence noted by the free standing large stone Menhirs installed at the site by shifting boulders manually from the hills ; and Period IV of the
early Modern Period . The skeletal remains of the Neolithic humans found at Burzahom are similar to those found in Harappa of the Indus Valley Civilization .
Burzahom 's ceramic industry was mostly of hunting based culture and is different from the Chinese Neolithic pottery . The economy of the people was found to be
based on hunting and gathering with a nascent stage of cultivation practices . Pottery made in Burzahom showed close affinity to those found in the Swat valley
in Pakistan , particularly in respect of its shapes and decorations of the black ware pottery .
</item 18>

<item 19>
Burzahom archaeological site
The pottery found at the site were in an early stage of hand crafting , of the coarse variety , in steel - grey , dull red , brown , and buff colours with mat
prints at the bottom ; they were in the shape of bowl , vase and stem . The antiquities did not reveal any signs of burials sites . Late Kot - Diji type pots
were found belonging to Period Ib . Period II ( edit ) In the Period II , the finds excavated revealed that people had moved out from pit dwelling to structures
built at the ground level . However , the pits and its associated chambers formed the base floor of the superstructure , which was made up by filling the pits
and covering it with mud plaster , and occasionally painted in red ochre . Post-holes around the pits revealed that the superstructures were made of wood built
over compacted Karewa soil floors . This period also brought out , for the first time , the burial customs of the Neolithic people . Both human and animal
skeletons were found in deep oval shaped pits , located either below the floors of the dwelling units or in its precincts . These pits were filled with ash ,
stones and potsherds .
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
=== END ITEM id=7ece04281bb50a68 ===

=== ITEM id=ac8f5188e8f94637 ===
Gold sentences and facts:
Sentence 0: Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual , and that , during sex , he strangled her so aggressively she had to be revived .
  Fact 0.0: Rose Stagg (played by Valene Kane) had a sexual relationship with Paul while at university.
  Fact 0.1: During a night of passion, Paul tried to strangle Rose Stagg to death.
  Fact 0.2: As the Belfast Strangler comes to the attention of the public, Rose Stagg notices the similarities.
  Fact 0.3: Rose Stagg contacts her close friend Reed Smith.
  Fact 0.4: Rose Stagg's husband was unaware the attack had taken place.
  Fact 0.5: Rose Stagg is later kidnapped and held captive by Spector.
  Fact 0.6: Rose Stagg is later found unconscious in a car trunk.
  Fact 0.7: During series three, Rose Stagg reveals that her sexual relationship with Paul was entirely consensual.
  Fact 0.8: During sex, Paul strangled Rose Stagg so aggressively that she had to be revived.
Sentence 1: Actor Character Series 1 Series 2 Series 3 Total Appearances 5 6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13 Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi Prof. Reed Smith N / A N / A 9 Richard Clements DC Rick Turner N / A N / A N / A N / A 9 Colin Morgan DS Tom Anderson N / A 9 Karen Hassan Annie Brawley N / A N / A N / A N / A 8 Jonjo O'Neill Tom Stagg N / A N / A N / A 7 Nick Lee Ned Callan N / A N / A N / A 6 Brian Milligan James Tyler N / A N / A N / A 6 Seainin Brennan Liz Tyler N / A N / A N / A N / A 5 Ben Peel DS James Olson N / A N / A 5 Ian McElhinney Morgan Monroe N / A N / A 5 Aidan McArdle Sean Healy N / A 5 Ruth Bradley Wallace N / A 5 Michael McElhatton DI Rob Breedlove N / A Frank McCusker DCI Garrett Brink N / A N / A Aisling Bea Kiera Sheridan N / A N / A Barry Ward Dr. Patrick Spencer N / A N / A Krister Henriksson Dr. August Larson N / A Laura Donnelly Sarah Kay N / A N / A Richard Coyle Dr. Joe O'Donnell N / A N / A N / A Denise Gough Dr. Alison Walden N / A N / A Seán McGinley Fr . Peter Jensen N / A N / A Genevieve O'Reilly DCI Joan Kinkead N / A N / A Martin McCann David Alvarez N / A N / A
  Fact 1.0: The cast table lists each actor's character and appearances across series one to three, with episode numbers 5 to 17 as column headers.
  Fact 1.1: Gillian Anderson plays DSI Stella Gibson, with 17 total appearances.
  Fact 1.2: Jamie Dornan plays Paul Spector, with 17 total appearances.
  Fact 1.3: John Lynch plays ACC Jim Burns, with 17 total appearances.
  Fact 1.4: Aisling Franciosi plays Katie Benedetto, with 16 total appearances.
  Fact 1.5: Bronagh Waugh plays Sally Ann Spector, with 15 total appearances.
  Fact 1.6: Niamh McGrady plays PC Danielle Ferrington, with 15 total appearances.
  Fact 1.7: Stuart Graham plays DCI Matthew Eastwood, with 13 total appearances.
  Fact 1.8: Bronágh Taggart plays DC Gail McNally, with 12 total appearances.
  Fact 1.9: Valene Kane plays Rose Stagg, with 11 total appearances.
  Fact 1.10: Emmett J. Scanlan plays DC Glen Martin, with 10 total appearances.
  Fact 1.11: Archie Panjabi plays Prof. Reed Smith, with 9 total appearances.
  Fact 1.12: Richard Clements plays DC Rick Turner, with 9 total appearances.
  Fact 1.13: Colin Morgan plays DS Tom Anderson, with 9 total appearances.
  Fact 1.14: Karen Hassan plays Annie Brawley, with 8 total appearances.
  Fact 1.15: Jonjo O'Neill plays Tom Stagg, with 7 total appearances.
  Fact 1.16: Nick Lee plays Ned Callan, with 6 total appearances.
  Fact 1.17: Brian Milligan plays James Tyler, with 6 total appearances.
  Fact 1.18: Seainin Brennan plays Liz Tyler, with 5 total appearances.
  Fact 1.19: Ben Peel plays DS James Olson, with 5 total appearances.
  Fact 1.20: Ian McElhinney plays Morgan Monroe, with 5 total appearances.
  Fact 1.21: Aidan McArdle plays Sean Healy, with 5 total appearances.
  Fact 1.22: Ruth Bradley plays Wallace, with 5 total appearances.
  Fact 1.23: Michael McElhatton plays DI Rob Breedlove.
  Fact 1.24: Frank McCusker plays DCI Garrett Brink.
  Fact 1.25: Aisling Bea plays Kiera Sheridan.
  Fact 1.26: Barry Ward plays Dr. Patrick Spencer.
  Fact 1.27: Krister Henriksson plays Dr. August Larson.
  Fact 1.28: Laura Donnelly plays Sarah Kay.
  Fact 1.29: Richard Coyle plays Dr. Joe O'Donnell.
  Fact 1.30: Denise Gough plays Dr. Alison Walden.
  Fact 1.31: Seán McGinley plays Fr. Peter Jensen.
  Fact 1.32: Genevieve O'Reilly plays DCI Joan Kinkead.
  Fact 1.33: Martin McCann plays David Alvarez.

Retrieved items:
<item 1>
List of The Fall characters
Gibson relies on her heavily during the investigative process . Rose Stagg ( edit ) Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul
whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg
notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive
by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual
, and that , during sex , he strangled her so aggressively she had to be revived . DC Glen Martin ( edit ) DC Glen Martin ( Emmett Scanlan ) , a capable
detective with a somewhat boyish attitude towards his work . Martin is an invaluable member of Gibson 's team and , during series two , takes on a more
prominent role in the decision making process . He is partnered with DC Gail McNally , and is fiercely protective of her , though not to a fault .
</item 1>

<item 2>
Lee loses his voice, and Rosemary’s attempt to run the mill causes trouble. At the café, new cook Carson helps Abigail compete with Wyatt, while Elizabeth tries
to understand two bullying railroad boys and their family’s grief. Bill captures mystery witness A.J. Foster, but Wyatt’s men pursue them. In “Courageous
Hearts,” Elizabeth asks Russ to help his sons mourn their mother; Bill’s plan to bring A.J. to testify faces danger, Carson reveals his secret, and Rose
</item 2>

<item 3>
In “A Gentle Heart,” Rosemary confesses her love and fear of losing Lee while he is injured, unaware he can hear her. In “Heartbreak,” Lee worries she’ll leave
for a Hollywood movie job, but Rosemary chooses their life in Hope Valley, and he proposes. They marry in the season 3 finale, with Jack as Lee’s best man.
Elizabeth’s romantic younger sister, Julie, often falls for unsuitable men; her season 2 involvement with Jack’s brother Tom
</item 3>

<item 4>
Rosemary’s friendship with Elizabeth deepens in season 3, while her romance with sawmill owner Lee Coulter blossoms. She supports Lee’s work helping new
settlers, and they share their first kiss. After Lee is injured, Rosemary confesses her love. Offered her dream acting job in Hollywood, she chooses to stay in
Hope Valley with Lee. He proposes, and they marry in the season finale, with Elizabeth and Abigail as her attendants. Rosemary also writes a weekly
</item 4>

<item 5>
When Calls the Heart
as Charles Kensington Mamie Laverock as Rosaleen Sullivan Adrian Hough as Reverend Anderson Lynda Boyd as Grace Thatcher Will Verchere - Gopaulsingh as Caleb
Dunbar Ali Skovbye as Becky Hastings Garwin Sanford as William Thatcher Laura Bertram as Mary Dunbar Derek Hamilton as Dewitt Graves Niall Matter as Shane
Cantrell ( season 4 ) Spencer Drever as Cyrus Rivera ( season 4 ) Josie Bissett as AJ Foster Characters ( edit ) This section may contain an excessive amount of
intricate detail that may only interest a specific audience . Please help by spinning off or relocating any relevant information , and removing excessive detail
that may be against Wikipedia 's inclusion policy . ( April 2018 ) ( Learn how and when to remove this template message ) Elizabeth Thatcher Thornton is an
independent , strong - minded , passionate and dedicated young teacher from the city . The middle daughter of William and Grace Thatcher , Elizabeth has two
sisters , older sister Viola and younger sister Julie .
</item 5>

<item 6>
List of The Fall characters
List of the Fall characters - wikipedia List of the Fall characters Jump to : navigation , search The Fall , starring Gillian Anderson , is a British - Irish
drama series produced by Artists Studio and created by Allan Cubitt . It premiered in the Republic of Ireland at 21 : 30 on 12 May 2013 , and in the UK on BBC
Two at 21 : 00 on 13 May 2013 . The series features Jamie Dornan , with John Lynch , Bronagh Waugh , Stuart Graham , and Niamh McGrady . Contents ( hide ) 1
Cast overview 2 Main characters 2.1 Det . Supt . Stella Gibson 2.2 Peter Paul Spector 2.3 Asst . Ch . Constable Jim Burns 2.4 Katie Benedetto 2.5 Sally Ann
Spector 2.6 PC Danielle Ferrington 2.7 Det . Ch . Insp . Matthew Eastwood 2.8 DC Gail McNally 2.9 Rose Stagg 2.10 DC Glen Martin 2.11 Professor Reed Smith 2.12
DC Rick Turner 2.13 Det .
</item 6>

<item 7>
When Calls the Heart
He later tells her that his son died , as well as his wife . However , his wife , Nora , comes to confront him in season 2 's `` Heart 's Desire . '' Henry
Gowen is a cold , cynical man who formerly owned the coal mine . After the mine was shut down , Henry became the mayor of Hope Valley and still creates a cold ,
cynical presence whenever people are around him . Henry is highly disliked and feared in the town . He frequently uses bribery to get what he wants , which is
never for the good of the town . Rosemary `` Rosie '' LeVeaux Coulter is a flamboyant , enthusiastic actress from New York . She was briefly engaged to Jack
Thornton , but they both realized that it would n't work out . Rosie immediately disliked Elizabeth and viewed her as `` the competition , '' but eventually
came to really care about Elizabeth , even if she has a hard time showing it . At the beginning of season 2 , Rosemary began working at the cafe with Abigail
and the two quickly became friends . Spending time with Abigail helped tone down some of Rosemary 's enthusiasm and made her a more likable person .
</item 7>

<item 8>
Crazy Eyes (character)
In season two , episode three ( `` Hugs Can Be Deceiving '' ) , Eden Wiggins , and Taliyah Whitaker portray the 10 - year - old and 5 - year - old versions of
Warren . Throughout the first two seasons , it is shown that Warren aspires `` to be included '' and `` to make friends and be valued '' . The character is
known for her bantu knots , an awkward grin , and her crazy eyes . Storylines ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( June 2017 ) ( Learn how and when to remove
this template message ) Season 1 ( edit ) Suzanne is fixated on Piper Chapman ( Taylor Schilling ) at the beginning of the season . When Chapman , who has
offended prison matriarch Red ( Kate Mulgrew ) , seems hopelessly isolated , Suzanne is the only inmate not too intimidated to help her . She helps Chapman by
getting jalapeños , so she can put them in a medicinal lotion for Red 's sore back , and Red forgives Chapman .
</item 8>

<item 9>
Lee shares a mutual attraction with Rosemary, who initially rejects him. He enlists Molly Sullivan to make her jealous, and Rosemary eventually accepts his
suit, valuing his kindness and patience despite her prickly nature. With Rosemary’s help, Lee outwits Mr. Gowen. He enjoys friendship and romantic advice with
Jack Thornton. In season 3, Lee’s mill is sabotaged, but Bill and Jack uncover the culprit. Rosemary gives up the theatre Lee promised to build;
</item 9>

<item 10>
When Calls the Heart
Rosemary even came to like Elizabeth , even if only on an acquaintance level . Truthfully , she cares about everyone in Hope Valley , especially Lee , with whom
she shares an mutual attraction . When Rosie is not spending time with Lee , talking to Abigail , or dreaming about the glamorous life of an actress , she can
often be found somewhere writing her weekly advice column for Hope Valley 's newspaper ! In season 3 , Rosemary 's friendship with Elizabeth deepened . Instead
of viewing her as an adversary , she finds a friend in Elizabeth . Throughout season 3 , Rosemary 's relationship with Lee becomes more romantic . In `` Heart
Of A Hero , '' seeing that Lee needs to spend more time at the sawmill to help the new settlers find jobs , Rosemary tells Lee that the theatre does n't have to
be built . He insists , but she says how important his job is . He smiles and tells her he will one day build her theatre , telling her that she is `` the best
part of his life . '' The couple shares in their first kiss . In `` A Gentle Heart , '' Lee is injured .
</item 10>

<item 11>
Republic of Doyle
Jake realizes he has other problems too ; his mischievous older brother , Christian makes an unexpected visit to his house , greeting him in the kitchen . After
Christian offends Jake , their relationship swiftly intensifies . The last episode of the season shows the characters ' struggle to keep their republic strong
as their relationships fall apart . Season two ( edit ) Season Two begins with Rose , Mal 's partner , dealing with the consequences of his recent heart attack
. Meanwhile , Jake and Leslie take initiatives to move past the hiccups in their relationship and move on from one another . Tinny , Jake 's niece , embarks on
an investment in order to raise personal funds , meanwhile , Mal discovers a secret that Rose has kept from him ; her mother stole her engagement ring . Jake
learns what Leslie sees their relationship as . As the season progresses , so does Tinny 's income business along with the amount of friends she makes . Jake as
well as the viewers are introduced to Allison , the crown attorney . Meanwhile , Mal and Rose experience issues in their marriage but are quickly able to
recover and move forward .
</item 11>

<item 12>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 12>

<item 13>
List of The Fall characters
`` BBC Two Sets Premiere Date For ' The Fall ' '' . TVWise . Retrieved 1 May 2013 . External links ( edit ) The Fall at BBC Programmes The Fall on RTÉ The Fall
on Netflix The Fall on IMDb The Fall at Rotten Tomatoes The Fall Trailer at ZDF Enterprises The Fall on Facebook Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_The_Fall_characters&oldid=811099612 '' Categories : Lists of drama television characters Lists of British
television series characters Lists of Irish television series characters Hidden categories : Use dmy dates from January 2017 Use British English from January
2017 BBC programme ID not in Wikidata Talk Contents About Wikipedia Add links This page was last edited on 19 November 2017 , at 14 : 36 . About Wikipedia
</item 13>

<item 14>
Jessica Jones (season 2)
As Kilgrave does appear in the season , Rosenberg felt it was important to have him return to `` be that mirror again '' for Jones , as he is `` such a part of
her construction and her dilemma '' . Rosenberg also hoped to `` further expand on the ensemble and on Jessica 's world '' by giving more screen time to
supporting characters , noting that in the first season , `` the trick of a show that 's called Jessica Jones ( is if ) she 's not in the scene , it 's not a
guarantee that scene will end up in the final picture . You have to earn secondary character stories . You have to flesh them out enough so that they can
eventually carry stories of their own '' in future seasons . She also wanted to continue to explore the relationship between Jones and Trish Walker , stating ``
That is the core relationship in the piece . It is about female friendship , it is about how friends evolve -- they 're sisters , really -- and it 's about how
they evolve and ping off each other . ''
</item 14>

<item 15>
List of The Fall characters
Ch . Insp . Joan Kinkead 2.33 David Alvarez 3 References 4 External links Cast overview ( edit ) Actor Character Series 1 Series 2 Series 3 Total Appearances 5
6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto
N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13
Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi
Prof.
</item 15>

<item 16>
The cast list includes Donald Melvald, Joyce’s employer; Steve’s former friends Tommy and Carol; Hawkins Lab agent Robert; and the Holland family. Terry Ives,
Eleven’s biological mother, believes her daughter Jane was taken after birth and is now unaware of her surroundings. Season two introduces Kali/Eight, an
escaped Lab subject with illusion powers, her crew, and Dustin’s mother Claudia and conspiracy theorist Murray. Other roles include Lucas and Erica’s parents,
Nancy’s classmate,
</item 16>

<item 17>
When Calls the Heart
She has a daughter Rosaleen . In season 1 's `` A Telling Silence , '' Rosaleen has trouble in school because she misses her father so much . When she runs away
, Elizabeth finds her in the mine , feeling guilty that she did n't bring her father his lunch the day of the disaster because she wanted to play with a friend
instead . She fears her mother will blame her , but Elizabeth convinces her that Molly will `` say that she loves her more than life itself . '' Molly is
reunited with her daughter , to the joy of the town 's people . In season 2 's `` With All My Heart , '' Lee feels it 's time to `` play hard to get '' with
Rosemary , so he enlists help from Molly . She pretends to be interested in him romantically . This ploy works and Rosemary admits that she does in fact like
him . Molly is a kind woman and was among the first to welcome Elizabeth to town . Clara Stanton is the wife of Abigail 's late son Peter , and is a sweet ,
quiet , and sensitive young woman .
</item 17>

<item 18>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 18>

<item 19>
In Season 2, Elizabeth and Jack grow closer after their first kiss, but her family life and feelings for Charles complicate matters. The mining trial renames
Coal Valley as Hope Valley; Jack returns to rebuild its church and school. After Elizabeth returns, she and Jack discuss their future, and he encourages her
writing. Abigail and Bill face romantic uncertainty, while Rosemary reconsiders her ambitions and relationship with Lee. In Season 3, Jack’s mother arrives, and
Abigail and Frank
</item 19>

<item 20>
Slasher (TV series)
Season 2 : Guilty Party ( 2017 ) ( edit ) Slasher 's 8 - episode second season centers around a horrific secret that a group of former summer camp counselors
have buried long ago . Due to a changing circumstance , they must return to their resort in the dead of winter to retrieve the body of Talvinder , whom they
murdered while they were camp counsellors , five years earlier . They get surprised when they ca n't find the body at the campsite . Later , the group start
dying one by one at the hands of a mysterious person wearing a parka , which also alerts the second group of counselors at the resort . Eventually , it 's
revealed that Judith is the killer , and another character , Wren , is actually Owen `` Wren '' Turnbull , her son who committed suicide after being framed for
Talvinder 's murder , and is a figment of Judith 's imagination . Owen wrote a letter to his mother , asking her to get justice for him before hanging himself .
</item 20>
=== END ITEM id=ac8f5188e8f94637 ===

=== ITEM id=3c3d7ec2685b2ae9 ===
Gold sentences and facts:
Sentence 0:  His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".
  Fact 0.0: The exploits of the man referred to here in that battle were described by Hal Moore.
  Fact 0.1: Hal Moore described the exploits in the book 'We Were Soldiers Once and Young'.
Sentence 1: Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.
  Fact 1.0: Harold Gregory 'Hal' Moore, Jr. was born on February 13, 1922.
  Fact 1.1: Harold Gregory 'Hal' Moore, Jr. died on February 10, 2017.
  Fact 1.2: Harold Gregory 'Hal' Moore, Jr. was a United States Army lieutenant general.
  Fact 1.3: Harold Gregory 'Hal' Moore, Jr. was an author.

Retrieved items:
<item 1>
Frank A. Armstrong
Frank Alton Armstrong Jr. (May 24, 1902 – August 20, 1969) was a lieutenant general of the United States Air Force.

 As a brigadier general in the United States Army Air Forces during World War II, he was the inspiration for the main character in the novel and subsequent
film, "Twelve O'Clock High."

 After the war, he held a variety of senior leadership positions prior to and following the establishment of the USAF as an independent service in 1947.

 Promoted to major general in 1950, he advanced to lieutenant general in 1956 and retired at that rank in 1962.
</item 1>

<item 2>
A military-reference compilation profiles U.S. and Allied commanders, special forces, intelligence officials, organizations, ranks, honors, and memorials. It
surveys major battles and campaigns from the Civil War and World War II—including the Pacific, Mediterranean, Normandy, and Germany—as well as Ia Drang and
later operations. Topics also include WWII casualties, the EA-18G Growler and Australian airbases, naval ships and carriers, and weapons ranging from the
Vickers gun to Pershing II
</item 2>

<item 3>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 3>

<item 4>
The text profiles military leaders across the U.S. and Allied services. James Winnefeld was U.S. vice chairman of the Joint Chiefs (2011–15); Matthew Ridgway
led airborne forces in WWII; Arthur Tedder and naval officers Arthur Power and Algernon Willis helped plan or execute Allied Mediterranean campaigns. Hal Moore
and Myron Diduryk served at Ia Drang. George Finch built the Air National Guard; Mark Mitchell earned the Distinguished Service Cross in Afghanistan. Other
</item 4>

<item 5>
Ralph P. Cousins
Ralph Pittman Cousins was an officer in the U.S. Army from 1915 to 1946.

 Born in Mexia, Texas in 1891, he graduated from the United States Military Academy in 1915.

 He served in the Cavalry before transferring to the Air Corps.

 He served in a variety of command position in the newly created air service of the U.S. Army and was instrumental in designing the model for what would become
the commercial aviation system.

 His highest grade was a major general.

 Schools under his command trained many of the aircrews who served in all theaters of World War II.

 After retiring from the Army, he became a businessman.

 Cousins died in 1964.

 He was memorialized as an air pioneer who helped bring American air power from it beginnings to its power in World War II.
</item 5>

<item 6>
Richard E. Cavazos
Richard Edward Cavazos (born January 31, 1929), a Korean War recipient of the Distinguished Service Cross as a first lieutenant, who advanced in rank to become
the United States Army's first Hispanic four-star general.

 During the Vietnam War, as a lieutenant colonel, Cavazos was awarded a second Distinguished Service Cross.

 In 1976, Cavazos became the first Mexican American to reach the rank of brigadier general in the U.S. Army.

 Cavazos served with great distinction for thirty-three years, with his final command as head of the U.S. Army Forces Command.
</item 6>

<item 7>
Field marshal
Field marshal (or field-marshal, abbreviated as FM) ( , ) is a very senior military rank, ordinarily senior to the general officer ranks.

 Usually it is the highest rank in an army, and when it is, few (if any) persons are appointed to it.

 It is considered as a five-star rank (OF-10) in modern-day armed forces in many countries.

 Promotion to the rank of field marshal in many countries historically required extraordinary military achievement by a general (a wartime victory).

 However, the rank has also been used as a divisional command rank and also as a brigade command rank.

 Examples of the different uses of the rank include Austria-Hungary, Prussia and Germany for an extraordinary achievement; Spain and Mexico for a divisional
command (Spanish: "mariscal de campo" ); and France, Portugal and Brazil for a brigade command (French: "maréchal de camp" , Portuguese: "marechal de campo" ).
</item 7>

<item 8>
William K. MacNulty
William Kirk MacNulty (May 22, 1892 - August 3, 1964) was a U. S. Marine with a long and distinguished record.

 He was a young U.S. Marine Corps Second Lieutenant during World War One and saw action at the Battle of the Argonne Forest.

 He served as a captain during the Second U.S. Nicaraguan Campaign (1926–33).

 During the Second World War as Lieutenant Colonel he commanded the U.S. Marine Corps defense of Guam against overwhelming Imperial Japanese forces during the
First Battle of Guam.

 He was incarcerated by the Japanese as a prisoners of war.

 He was promoted to Brigadier General during captivity and retired from military service in 1946.

 He is buried at the Golden Gate National Cemetery in San Bruno, San Mateo County, California.
</item 8>

<item 9>
Michael Herr
Michael David Herr (April 13, 1940 – June 23, 2016) was an American writer and war correspondent, known as the author of "Dispatches" (1977), a memoir of his
time as a correspondent for "Esquire magazine" (1967–1969) during the Vietnam War.

 The book was called the best "to have been written about the Vietnam War" by "The New York Times Book Review"; novelist John le Carré called it "the best book
I have ever read on men and war in our time."

 Herr later was credited with pioneering the literary genre of the nonfiction novel, along with authors such as Truman Capote, Norman Mailer, and Tom Wolfe.
</item 9>

<item 10>
Motor Boys
The Motor Boys were the heroes of a popular series of adventure books for boys at the turn of the 20th century issued by the Stratemeyer Syndicate under the
pseudonym of Clarence Young.

 This series was published by Cupples & Leon and was issued with dustjackets and glossy frontispiece.

 Howard Garis (author of the Uncle Wiggily stories) wrote many, if not all, of these stories.
</item 10>

<item 11>
Hal Moore
Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.

 He was a recipient of the Distinguished Service Cross, which is the U.S. military's second highest decoration for valor, and was the first of his West Point
class (1945) to be promoted to brigadier general, major general, and lieutenant general.
</item 11>

<item 12>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 12>

<item 13>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 13>

<item 14>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 14>

<item 15>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 15>

<item 16>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 16>

<item 17>
Matthew Ridgway
General Matthew Bunker Ridgway (March 3, 1895 – July 26, 1993) was the 19 Chief of Staff of the United States Army.

 He served with great distinction during World War II, where he was the Commanding General (CG) of the 82nd Airborne Division, leading it in action in Sicily,
Italy and Normandy, before taking command of the newly formed XVIII Airborne Corps in August 1944, holding this post until the end of the war, commanding it in
the Battle of the Bulge, Operation Varsity and the Western Allied invasion of Germany.
</item 17>

<item 18>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 18>

<item 19>
Andrew Davis Bruce
Lieutenant General Andrew Davis Bruce (September 14, 1894 – July 28, 1969) was an American academic and soldier who served as the third president of the
University of Houston.

 He retired from the United States Army in 1954 as a lieutenant general after seeing action in both World War I and World War II and founding Fort Hood, Texas.

 Three countries, France, the Philippines, and the United States, awarded him service medals, including the Distinguished Service Cross, the U.S. Army's second
highest military decoration.

 Bruce is interred in Arlington National Cemetery.
</item 19>

<item 20>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 20>
=== END ITEM id=3c3d7ec2685b2ae9 ===

=== ITEM id=d80bdfea3dcce042 ===
Gold sentences and facts:
Sentence 0: The Walking Dead Cover of The Walking Dead No. 1 . Art by Tony Moore . Publication information Publisher Image Comics Schedule Monthly Format Ongoing series Genre Post-apocalyptic Publication date October 2003 -- present No. of issues 178 Creative team Created by Robert Kirkman Tony Moore Written by Robert Kirkman Artist ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Penciller ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Inker ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Stefano Gaudiano ( # 115 -- present ) Letterer ( s ) Robert Kirkman ( # 1 -- 19 ) Rus Wooton ( # 20 -- present ) Colorist ( s ) Tony Moore ( # 1 -- 5 ) Cliff Rathburn ( # 6 -- present ) Editor ( s ) Aubrey Sitterson ( # 55 -- 70 ) Sina Grace ( # 67 -- 96 ) Sean Mackiewicz ( # 97 -- present )
  Fact 0.0: The Walking Dead No. 1 has a cover with art by Tony Moore.
  Fact 0.1: The Walking Dead is published by Image Comics.
  Fact 0.2: The Walking Dead has a monthly publication schedule.
  Fact 0.3: The Walking Dead is an ongoing series.
  Fact 0.4: The Walking Dead is a post-apocalyptic comic.
  Fact 0.5: The Walking Dead was published from October 2003 to the present.
  Fact 0.6: The Walking Dead has 178 issues.
  Fact 0.7: The Walking Dead was created by Robert Kirkman and Tony Moore.
  Fact 0.8: Robert Kirkman wrote The Walking Dead.
  Fact 0.9: Tony Moore was the artist for issues 1 to 6 of The Walking Dead.
  Fact 0.10: Charlie Adlard was the artist from issue 7 of The Walking Dead to the present.
  Fact 0.11: Tony Moore was the penciller for issues 1 to 6 of The Walking Dead.
  Fact 0.12: Charlie Adlard was the penciller from issue 7 of The Walking Dead to the present.
  Fact 0.13: Tony Moore was the inker for issues 1 to 6 of The Walking Dead.
  Fact 0.14: Charlie Adlard was the inker from issue 7 of The Walking Dead to the present.
  Fact 0.15: Stefano Gaudiano was an inker of The Walking Dead from issue 115 to the present.
  Fact 0.16: Robert Kirkman was the letterer of The Walking Dead for issues 1 to 19.
  Fact 0.17: Rus Wooton was the letterer of The Walking Dead from issue 20 to the present.
  Fact 0.18: Tony Moore was the colorist of The Walking Dead for issues 1 to 5.
  Fact 0.19: Cliff Rathburn was the colorist of The Walking Dead from issue 6 to the present.
  Fact 0.20: Aubrey Sitterson was an editor of The Walking Dead for issues 55 to 70.
  Fact 0.21: Sina Grace was an editor of The Walking Dead for issues 67 to 96.
  Fact 0.22: Sean Mackiewicz was an editor of The Walking Dead from issue 97 to the present.
Sentence 1: The Walking Dead debuted in 2003 , published by Image Comics , with art by Tony Moore for the first six issues and Cliff Rathburn shading the art after issue five . Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the first four trade paperbacks . The remainder were done by Adlard .
  Fact 1.0: The Walking Dead debuted in 2003.
  Fact 1.1: The Walking Dead was published by Image Comics.
  Fact 1.2: Tony Moore did the art for the first six issues of The Walking Dead.
  Fact 1.3: Cliff Rathburn shaded the art of The Walking Dead after issue five.
  Fact 1.4: Charlie Adlard took over as artist of The Walking Dead on issue 7.
  Fact 1.5: Robert Kirkman approached Charlie Adlard before Adlard took over as artist on issue 7.
  Fact 1.6: Tony Moore did the cover art for the first twenty-four issues of The Walking Dead.
  Fact 1.7: Tony Moore did the cover art for the first four trade paperbacks of The Walking Dead.
  Fact 1.8: Charlie Adlard did the remainder of the cover art of The Walking Dead.

Retrieved items:
<item 1>
The Walking Dead (comic book)
17 : Something To Fear 1 - 60706 - 615 - 7 November 21 , 2012 The Walking Dead # 97 -- 102 May 2012 -- September 2012 9 5 The Walking Dead Vol. 18 : What Comes
After 1 - 60706 - 687 - 4 June 18 , 2013 The Walking Dead # 103 -- 108 October 2012 -- March 2013 The Walking Dead Vol. 19 : March To War 1 - 60706 - 818 - 4
November 13 , 2013 The Walking Dead # 109 -- 114 April 2013 -- September 2013 10 The Walking Dead Vol. 20 : All Out War ( Part One ) 1 - 60706 - 882 - 6 March
11 , 2014 The Walking Dead # 115 -- 120 October 2013 -- January 2014 The Walking Dead Vol.
</item 1>

<item 2>
The Walking Dead (comic book)
21 : All Out War ( Part Two ) 1 - 63215 - 030 - 1 July 29 , 2014 The Walking Dead # 121 -- 126 February 2014 -- April 2014 11 6 The Walking Dead Vol. 22 : A New
Beginning 1 - 63215 - 041 - 7 November 5 , 2014 The Walking Dead # 127 -- 132 May 2014 -- October 2014 The Walking Dead Vol. 23 : Whispers Into Screams 1 -
63215 - 258 - 4 May 12 , 2015 The Walking Dead # 133 -- 138 October 2014 -- March 2015 12 The Walking Dead Vol. 24 : Life And Death 1 - 63215 - 402 - 1 August
26 , 2015 The Walking Dead # 139 -- 144 March 2015 -- July 2015 The Walking Dead Vol.
</item 2>

<item 3>
The Walking Dead (comic book)
29 : Lines We Cross 1 - 53430 - 497 - 5 March 13 , 2018 The Walking Dead # 169 -- 174 July 2017 -- December 2017 15 8 Hardcovers ( edit ) All hardcovers contain
the contents of the comics , including the covers , and in some cases bonus material . The books ' trim size is larger than the paperbacks . Each hardcover
contains two story arcs from the series . Signed versions of the books are available , each limited to 310 pieces . Title ISBN Release Date Collected Material
Cover Character The Walking Dead : Book One 978 - 1582406190 July 19 , 2006 The Walking Dead # 1 -- 12 Rick The Walking Dead : Book Two 978 - 1582406985 March 7
, 2007 The Walking Dead # 13 -- 24 Michonne The Walking Dead : Book Three 978 - 1582408255 December 19 , 2007 The Walking Dead # 25 -- 36 The Governor The
Walking Dead : Book Four 978 - 1607060000 October 29 ,
</item 3>

<item 4>
The Walking Dead (comic book)
The Walking Dead v1 : Days Gone Bye , 1 : 1 - 26 ( October 8 , 2003 ) , 1071 N. Batavia St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w )
, Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead v1 : Days Gone Bye , 2 : 1 - 26 ( November 12 , 2003 ) , 1071 N. Batavia
St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead
v1 : Days Gone Bye , 3 : 1 - 24 ( December 10 , 2003 ) , 1071 N. Batavia St.
</item 4>

<item 5>
The Walking Dead (comic book)
2017 Jay Bonansinga Collected editions ( edit ) The series has so far been assembled into the following collections : Trade paperbacks ( edit ) The trade
paperbacks collect story arcs of six issues each , but contain only the story and none of the original cover art from the comics . Each paperback follows the
convention of having a three - word title . The zombies in the cover art for each paperback form part of a larger image if placed end to end . Each story arc is
re-released in hardcover books containing two , omnibus editions containing four , and compendiums containing eight story arcs . Title ISBN Release Date
Collected Material Issues Published Hardcover Book Number Omnibus Number Compendium Number The Walking Dead Vol. 1 : Days Gone Bye 1 - 58240 - 358 - 9 May 12 ,
2004 The Walking Dead # 1 -- 6 October 2003 -- March 2004 The Walking Dead Vol.
</item 5>

<item 6>
The Walking Dead (comic book)
2005 Collects # 1 -- 24 The Walking Dead : Volume 2 Deluxe HC 1 - 60706 - 029 - 9 February 17 , 2009 Collects # 25 -- 48 The Walking Dead : Volume 3 Deluxe HC 1
- 60706 - 330 - 1 February 2 , 2011 Collects # 49 -- 72 The Walking Dead : Volume 4 Deluxe HC 1 - 60706 - 616 - 5 December 12 , 2012 Collects # 73 -- 96 The
Walking Dead : Volume 5 Deluxe HC 1 - 63215 - 042 - 5 November 19 , 2014 Collects # 97 -- 120 The Walking Dead : Volume 6 Deluxe HC 1 - 63215 - 521 - 4 December
2 , 2015 Collects # 121 -- 144 The Walking Dead : Volume 7 Deluxe HC 1 - 53430 - 335 - 9 November 7 , 2017 Collects # 145 -- 168 Compendium editions ( edit )
Softcover compendium editions collect 48 comic issues each .
</item 6>

<item 7>
The Walking Dead (comic book)
2008 The Walking Dead # 37 -- 48 Lori and Judith The Walking Dead : Book Five 978 - 1607061717 May 5 , 2010 The Walking Dead # 49 -- 60 Abraham The Walking Dead
: Book Six 978 - 1607063278 October 26 , 2010 The Walking Dead # 61 -- 72 Carl The Walking Dead : Book Seven 978 - 1607064398 October 18 , 2011 The Walking Dead
# 73 -- 84 Rick The Walking Dead : Book Eight 978 - 1607065937 September 26 , 2012 The Walking Dead # 85 -- 96 Andrea The Walking Dead : Book Nine 978 -
1607067986 September 17 , 2013 The Walking Dead # 97 -- 108 Negan The Walking Dead : Book Ten 978 - 1632150349 September 3 , 2014 The Walking Dead # 109 -- 120
Ezekiel The Walking Dead : Book Eleven 978 - 1632152718 February 25 ,
</item 7>

<item 8>
The Walking Dead (comic book)
12 : Life Among Them 1 - 60706 - 254 - 2 August 3 , 2010 The Walking Dead # 67 -- 72 November 2009 -- May 2010 The Walking Dead Vol. 13 : Too Far Gone 1 - 60706
- 329 - 8 November 23 , 2010 The Walking Dead # 73 -- 78 June 2010 -- October 2010 7 The Walking Dead Vol. 14 : No Way Out 1 - 60706 - 392 - 1 June 22 , 2011
The Walking Dead # 79 -- 84 November 2010 -- April 2011 The Walking Dead Vol. 15 : We Find Ourselves 1 - 60706 - 440 - 5 December 27 , 2011 The Walking Dead #
85 -- 90 May 2011 -- October 2011 8 The Walking Dead Vol. 16 : A Larger World 1 - 60706 - 559 - 2 June 6 , 2012 The Walking Dead # 91 -- 96 November 2011 --
April 2012 The Walking Dead Vol.
</item 8>

<item 9>
The Walking Dead (comic book)
Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the
first four trade paperbacks . The remainder were done by Adlard . When the television series premiered in October 2010 , Image Comics announced The Walking Dead
Weekly . The first 52 issues of the series began to be reprinted on January 5 , 2011 , with one issue per week for a year . The series is periodically
re-published in trade paperbacks which contain six issues each , hardcover books with twelve issues and occasional bonus material , omnibus editions of twenty -
four issues , and compendium editions of forty - eight issues . Story arcs ( edit ) Volume 1 : Days Gone Bye ( Issues 1 -- 6 ) Rick Grimes , a sheriff 's deputy
from Kentucky , is wounded in the line of duty and emerges from a coma to find the world overrun by the undead . He returns home to find his house ransacked and
his wife and son gone .
</item 9>

<item 10>
The Walking Dead (comic book)
It focuses on Rick Grimes , a Kentucky deputy who is shot in the line of duty and awakens from a coma in a zombie apocalypse that has resulted in a state - wide
quarantine . After joining with other survivors , including his loved ones , he gradually takes on the role of leader of a community as it struggles to survive
the zombie apocalypse . First issued in 2003 by publisher Image Comics , the comic is written by Kirkman with art by Moore ( issues No. 1 -- 6 ) and Charlie
Adlard ( issue No. 7 onward ) . Moore continued to do the covers through issue No. 24 . The Walking Dead received the 2007 and 2010 Eisner Award for Best
Continuing Series at San Diego Comic - Con International . The series was adapted into the AMC television series The Walking Dead , which premiered in 2010 .
The television program loosely follows the storyline of the comic book .
</item 10>
=== END ITEM id=d80bdfea3dcce042 ===
