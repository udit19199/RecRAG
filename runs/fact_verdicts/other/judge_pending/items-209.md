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

This file has 5 items.

=== ITEM id=67d3e4e47c20d152 ===
Gold sentences and facts:
Sentence 0: The Data Universal Numbering System, abbreviated as DUNS or D-U-N-S, is a proprietary system developed and regulated by Dun & Bradstreet (D&B) that assigns a unique numeric identifier, referred to as a "DUNS number" to a single business entity.
  Fact 0.0: The Data Universal Numbering System is abbreviated as DUNS or D-U-N-S.
  Fact 0.1: The Data Universal Numbering System is a proprietary system.
  Fact 0.2: The Data Universal Numbering System is developed by Dun & Bradstreet (D&B).
  Fact 0.3: The Data Universal Numbering System is regulated by Dun & Bradstreet (D&B).
  Fact 0.4: The Data Universal Numbering System assigns a unique numeric identifier to a single business entity.
  Fact 0.5: The unique numeric identifier is referred to as a DUNS number.
Sentence 1:  Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
  Fact 1.0: Dun & Bradstreet is often referred to as D&B.
  Fact 1.1: The company's database contains more than 265 million business records.
  Fact 1.2: The company's database contains business records worldwide.

Retrieved items:
<item 1>
Bell Labs
Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company,
owned by Finnish company Nokia.

 Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
</item 1>

<item 2>
Dental notation
Dental professionals, in writing or speech, use several different dental notation systems for associating information with a specific tooth.

 The three most common systems are the ISO System, Universal Numbering System, and Palmer notation method.

 The ISO system is used worldwide, and the Universal is used widely in the United States.

 The ISO System can be easily adapted to computerized charting.
</item 2>

<item 3>
Broward County Uniform Station Numbering
The Broward County Uniform Station Numbering system is a system by which all fire stations and fire apparatus in Broward County are numbered.

 The numbering system was developed by the Fire Chief's Association of Broward County in order to minimize confusion and create efficient radio communications
at large fires or emergency scenes, where multiple departments were working together.

 The system went into effect on October 1, 1990 after a large fire at GLS Fiberglass in Port Everglades in 1988.

 Prior to 1990, each fire department had its own numbering system, usually starting at 1 and proceeding to number each station that department operated from.

 At this large fire in Port Everglades, Dania Beach Fire Department, Hollywood Fire Department, Port Everglades Public Safety, and Fort Lauderdale Fire
Department all were on scene with their own Engine 1s.

 As a result, every time a person called for "Engine 1" on fireground radios, confusion would ensue.
</item 3>

<item 4>
Minkus catalogue
The Minkus catalogue was a comprehensive catalogue of American and worldwide postage stamps, edited by George A Tlamsa and published by Krause Publications.

 In the United States Minkus competed with the Scott catalogue as a distant second.

 Generally sold through department store stamp collecting departments, it had its own system of numbering stamps which was used in its catalogues and stamp
albums; Scott's numbering system is proprietary.

 The Minkus catalogue and numbering system was acquired by Amos Press in 2004 and no further editions were published.

 The last US catalog was the "2004 Krause-Minkus Standard Catalog of U.S. Stamps".
</item 4>

<item 5>
Dunston Checks In
Dunston Checks In is a 1996 American family comedy film starring Eric Lloyd, Graham Sack, Jason Alexander, Faye Dunaway, Rupert Everett, Paul Reubens, Glenn
Shadix, and introducing Sam the Orangutan as Dunston.

 It was written by John Hopkins and Bruce Graham and directed by Ken Kwapis.
</item 5>

<item 6>
H. Donald Wilson
Henry Donald Wilson (Nov. 21, 1923 - November 12, 2006), generally referred to as H. Donald Wilson was a database pioneer and entrepreneur.

 He was also the first president and one of the principal creators of the Lexis legal information system, and Nexis.

 An attorney by training who became an information industry innovator and a venture capital consultant to numerous businesses, Mr. Wilson was also an
internationalist and a conservationist.

 At the time of his death, he was chairman of Lessac Technologies Inc., a text-to-voice software venture based on nearly fifty years of partnership with Arthur
Lessac.
</item 6>

<item 7>
Dun &amp; Bradstreet
Dun & Bradstreet, Inc. () is a company that provides commercial data, analytics and insights for business, headquartered in Short Hills, a community in
Millburn, New Jersey, US.

 It offers a wide range of products, and services for risk and finance, operations and supply, and sales and marketing professionals, as well as research and
insights on global business issues, serving customers in government and industries such as communications, technology, strategic financial services, and
retail/telecommunications/manufacturing markets.

 Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
</item 7>

<item 8>
Universal Numbering System
The Universal Numbering System is a dental notation system for associating information to a specific tooth, and is commonly used in the United Kingdom.
</item 8>

<item 9>
Calypso Ichthyological Database
The Calypso Ichthyological Database numbering system is an open source free repository allowing the unique identification numbering of all fish species with a
six-numeral fixed number.

 This number remains the same throughout any alterations or taxonomic changes to the species' accepted current scientific name and allows for recording of
species data in 32 unique data fields including all previous names in 32 languages.

 It has been in use since 1994 and was pioneered by its inventor, Gerald H. Jennings, with the technical assistance of Terry Hall.

 It is accompanied by a vast photographic library of fish species and is free at the point of use to all researchers and academics.

 Much of the data is also available in published format and online.
</item 9>

<item 10>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 10>

<item 11>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 11>

<item 12>
Graph query row:
entity: Data Universal Numbering System
relationship: CREATED_BY
related: Dun & Bradstreet
</item 12>

<item 13>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 13>

<item 14>
United Nations (band)
The idea of the side project can be traced back to the early 2000s, but it was not until 2008 that United Nations took shape.

 Geoff Rickly has said the band started over tequila with Daryl Palumbo.

 At the start of the band, all members except for Rickly were under contracts with other record labels and were not legally permitted to work in projects
released by another, making it difficult for the official lineup of the band to be well known.

 However some members from the band's original line-up have been revealed through interviews and social media posts, such as Daryl Palumbo, Jonah Bayer and
Lukas Previn.

 Since Rickly was the only member whose primary band was not under contract, his name is the only one that could legally appear in press materials.

 Press photos of the band released in 2008 depict four people wearing Ronald Reagan masks.
</item 14>

<item 15>
Data Universal Numbering System
The Data Universal Numbering System, abbreviated as DUNS or D-U-N-S, is a proprietary system developed and regulated by Dun & Bradstreet (D&B) that assigns a
unique numeric identifier, referred to as a "DUNS number" to a single business entity.

 It was introduced in 1963 to support D&B's credit reporting practice.

 It is standard worldwide.

 DUNS users include the European Commission, the United Nations, and the United States government.

 More than 50 global industry and trade associations recognize, recommend, or require DUNS.

 The DUNS database contains over 250 million entries for businesses throughout the world.
</item 15>

<item 16>
University of California, Santa Barbara Library
The University of California, Santa Barbara Library is the university library system of the University of California, Santa Barbara in Santa Barbara,
California.

 The Library includes four facilities: Two libraries (the Main Library and the Music Library) and two annexes (Annex I and Annex II).

 The library has some three million print volumes, 30,000 electronic journals, 34,450 e-books, 900,055 digitized items, five million cartographic items
(including some 467,000 maps and 3.2 million satellite and aerial images), more than 3.7 million pieces of microform, 167,500 sound recordings, and 4,100
manuscripts.

 The Library states that it holds 3.2 mi of manuscript and archival collections.

 According to data collected by the American Library Association, as of July 2010 the UC Santa Barbara Library holds the 99th largest library collection in
America, reporting 2,948,999 volumes.
</item 16>

<item 17>
The Denver Dry Goods Company
The Denver Dry Goods Company, also known as "The Denver", was established in Denver, Colorado in 1879 by Michael.

 J. McNamara and L.H. Flanders as M.J. McNamara & Company and later The McNamara Dry Goods Company.

 The beginnings of the company can be traced back to 1876 when they had both worked as clerks at another dry goods store in Denver.

 In 1877, McNamara left that store and formed a partnership with Edgar H. Drew.

 After two years, Drew left and L. H. Flanders came on as co-owner.

 In 1893, McNamara turned the store's ownership over to Dennis Sheedy and Charles Kountz and in 1894, the company was reorganized under the name, "Denver Dry
Goods Company".

 For a while it was claimed to be the largest department store west of Chicago.

 A description on one postcard from 1916 read: "The Largest Store in the Central West, 400 Feet long-Seven Acres Floor Area, 1,200 Employees, A $1,500,000
Stock, 15th to 16th on California Street Denver Colorado".
</item 17>

<item 18>
ATA 100
"ATA 100" contains the reference to the ATA numbering system which is a common referencing standard for all commercial aircraft documentation.

 This commonality permits greater ease of learning and understanding for pilots, aircraft maintenance technicians, and engineers alike.

 The standard numbering system was published by the Air Transport Association on June 1, 1956.

 While the ATA 100 numbering system has been superseded, it continued to be widely used until it went out of date back in 2015, especially in documentation for
general aviation aircraft, on aircraft Fault Messages (for Post Flight Troubleshooting and Repair) and the electronic and printed manuals.
</item 18>

<item 19>
British National Bibliography
British National Bibliography (BNB) was established to publish a list of the books, journals and serials that are published in the United Kingdom and Republic
of Ireland.

 It also includes information on forthcoming titles.

 New books and serials have been recorded in the British National Bibliography (BNB) since 1950.

 The British National Bibliography was first established at the British Museum.

 This is the single most comprehensive listing of UK titles.

 UK and Irish publishers are obliged by legal deposit to send a copy of all new publications, including serial titles to BNB for listing.

 The BNB publish the list weekly in electronic form: the last printed weekly list appeared in December 2011.
</item 19>

<item 20>
Embase
Embase (often styled EMBASE for Excerpta Medica dataBASE) is a biomedical and pharmacological database of published literature designed to support information
managers and pharmacovigilance in complying with the regulatory requirements of a licensed drug.

 Embase, produced by Elsevier, contains over 28 million records from over 8,400 currently published journals from 1947 to the present.

 Through its international coverage, daily updates, and drug indexing with EMTREE, Embase enables tracking and retrieval of drug information in the published
literature.

 Each record is fully indexed and Articles in Press are available for some records and In Process are available for all records, ahead of full indexing.

 Embase's international coverage expands across biomedical journals from 90 countries and is available through a number of database vendors.
</item 20>
=== END ITEM id=67d3e4e47c20d152 ===

=== ITEM id=f267ca89b0aebdff ===
Gold sentences and facts:
Sentence 0: The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
  Fact 0.0: The Sahara is a desert.
  Fact 0.1: The Sahara's Arabic name is الصحراء الكبرى, transliterated aṣ-ṣaḥrāʼ al-kubrá, meaning 'the Great Desert'.
  Fact 0.2: The Sahara is the largest hot desert in the world.
  Fact 0.3: The Sahara is the third largest desert in the world, after Antarctica and the Arctic.
  Fact 0.4: The Sahara's area is 9,200,000 square kilometres (3,600,000 sq mi).
  Fact 0.5: The Sahara's area is comparable to the area of China.
  Fact 0.6: The Sahara's area is comparable to the area of the United States.
  Fact 0.7: The name 'Sahara' is derived from a dialectal Arabic word for 'desert'.
  Fact 0.8: The dialectal Arabic word is ṣaḥra (صحرا).

Retrieved items:
<item 1>
Sahara winds and rare rainfall create dunes and sand seas, stone plateaus, gravel plains (regs), dry valleys and lakes, and salt flats; the Richat Structure is
a notable feature in Mauritania. Major dissected, often volcanic ranges include the Aïr, Ahaggar, Saharan Atlas, Tibesti, Adrar des Iforas, and Red Sea hills.
Emi Koussi, a Tibesti shield volcano in Chad, is the Sahara’s highest peak. The
</item 1>

<item 2>
The Sahara is an extremely arid hot desert that can go years without rain. Its northern boundary meets Mediterranean ecosystems and is marked by date-palm
cultivation, the southern limit of esparto, and roughly the 100 mm annual-rainfall line. To the south, it borders the Sahel; botanical markers and the 150 mm
rainfall line indicate the boundary. Major cities include Nouakchott, Tamanrasset, Timbuktu, Agadez, Ghat, and
</item 2>

<item 3>
Sahara
The Saharan halophytics cover 54,000 square kilometres ( 21,000 sq mi ) including : the Qattara and Siwa depressions in northern Egypt , the Tunisian salt lakes
of central Tunisia , Chott Melghir in Algeria , and smaller areas of Algeria , Mauritania , and the southern part of Morocco . The Tanezrouft is one of the
harshest regions on Earth as well as one of the hottest and driest parts of the Sahara , with no vegetation and very little life . It is along the borders of
Algeria , Niger ) ) and Mali , west of the Hoggar mountains . Flora and fauna The flora of the Sahara is highly diversified based on the bio-geographical
characteristics of this vast desert . Floristically , the Sahara has three zones based on the amount of rainfall received -- the Northern ( Mediterranean ) ,
Central and Southern Zones . There are two transitional zones -- the Mediterranean - Sahara transition and the Sahel transition zone . The Saharan flora
comprises around 2800 species of vascular plants . Approximately a quarter of these are endemic . About half of these species are common to the flora of the
Arabian deserts .
</item 3>

<item 4>
Sahara
Oases support some life forms in extremely arid deserts . An intense Saharan dust storm sent a massive dust plume northwestward over the Atlantic Ocean on 2
March 2003 Butte naturally sculpted by the wind The Sahara covers large parts of Algeria , Chad , Egypt , Libya , Mali , Mauritania , Niger , Western Sahara ,
Sudan and Tunisia . It covers 9 million square kilometres ( 3,500,000 sq mi ) , amounting to 31 % of Africa . If all areas with a mean annual precipitation of
less than 250 mm were included , the Sahara would be 11 million square kilometres ( 4,200,000 sq mi ) . It is one of three distinct physiographic provinces of
the African massive physiographic division . The Sahara is mainly rocky hamada ( stone plateaus ) , Ergs ( sand seas - large areas covered with sand dunes )
form only a minor part , but many of the sand dunes are over 180 metres ( 590 ft ) high .
</item 4>

<item 5>
Sahara
Lake Victoria only recently became the source of the White Nile and dried out almost completely around 15 kya . The sudden subsequent movement of the ITCZ
southwards with a Heinrich event ( a sudden cooling followed by a slower warming ) , linked to changes with the El Niño - Southern Oscillation cycle , led to a
rapid drying out of the Saharan and Arabian regions , which quickly became desert . This is linked to a marked decline in the scale of the Nile floods between
2700 and 2100 BC . Ecoregions The major topographic features of the Saharan region . The Sahara comprises several distinct ecoregions . With their variations in
temperature , rainfall , elevation , and soil , these regions harbor distinct communities of plants and animals . The Atlantic coastal desert is a narrow strip
along the Atlantic coast where fog generated offshore by the cool Canary Current provides sufficient moisture to sustain a variety of lichens , succulents , and
shrubs . It covers an area of 39,900 square kilometers ( 15,400 sq mi ) in the south of Morocco and Mauritania .
</item 5>

<item 6>
Sahara
Sahara The Great Desert Desert A satellite image of the Sahara by NASA World Wind Countries Algeria , Chad , Egypt , Libya , Mali , Mauritania , Morocco , Niger
, Sudan , Tunisia Highest point Emi Koussi 3,415 m ( 11,204 ft ) - coordinates 19 ° 47 ′ 36 '' N 18 ° 33 ′ 6 '' E ﻿ / ﻿ 19.79333 ° N 18.55167 ° E ﻿ / 19.79333 ;
18.55167 Lowest point Qattara Depression − 133 m ( − 436 ft ) - coordinates 30 ° 0 ′ 0 '' N 27 ° 5 ′ 0 '' E ﻿ / ﻿ 30.00000 ° N 27.08333 ° E ﻿ / 30.00000 ;
27.08333 Length 4,800 km ( 2,983 mi ) , E / W Width 1,800 km ( 1,118 mi ) , N / S Area 9,200,000 km ( 3,552,140 sq mi ) Biome Desert This article contains
Arabic text .
</item 6>

<item 7>
Sahara
These schemes often lead to soil degradation and salinization . Researchers from Hacettepe University ( Yücekutlu , N. et al. , 2011 ) have reported that
Saharan soil may have bio-available iron and also some essential macro and micro nutrient elements suitable for use as fertilizer for growing wheat . History
People lived on the edge of the desert thousands of years ago since the end of the last glacial period . The Sahara was then a much wetter place than it is
today . Over 30,000 petroglyphs of river animals such as crocodiles survive , with half found in the Tassili n'Ajjer in southeast Algeria . Fossils of dinosaurs
, including Afrovenator , Jobaria and Ouranosaurus , have also been found here . The modern Sahara , though , is not lush in vegetation , except in the Nile
Valley , at a few oases , and in the northern highlands , where Mediterranean plants such as the olive tree are found to grow .
</item 7>

<item 8>
Sahara
Wind or rare rainfall shape the desert features : sand dunes , dune fields , sand seas , stone plateaus , gravel plains ( reg ) , dry valleys ( wadi ) , dry
lakes ( oued ) , and salt flats ( shatt or chott ) . Unusual landforms include the Richat Structure in Mauritania . Several deeply dissected mountains , many
volcanic , rise from the desert , including the Aïr Mountains , Ahaggar Mountains , Saharan Atlas , Tibesti Mountains , Adrar des Iforas , and the Red Sea hills
. The highest peak in the Sahara is Emi Koussi , a shield volcano in the Tibesti range of northern Chad . The central Sahara is hyperarid , with sparse
vegetation . The northern and southern reaches of the desert , along with the highlands , have areas of sparse grassland and desert shrub , with trees and
taller shrubs in wadis , where moisture collects . In the central , hyperarid region , there are many subdivisions of the great desert : Tanezrouft , the Ténéré
, the Libyan Desert , the Eastern Desert , the Nubian Desert and others .
</item 8>

<item 9>
Sahara desertification was traditionally attributed to axial shifts that raised temperatures and reduced rainfall about 5,400 years ago, though
7-million-year-old sand deposits have prompted reconsideration of its timeline. The Kiffian culture flourished in the Sahara 10,000–8,000 years ago during the
wet Neolithic Subpluvial. Remains at Gobero, Niger, mark an early, large Stone Age burial site. Kiffians were tall, skilled hunters who likely
</item 9>

<item 10>
Sahara
Sahara Overland . Trailblazer Guides . Wade , Lizzie ( 2015 ) . Drones and Satellites Spot Lost Civilizations in Unlikely Places . Science ( American
Association for the Advancement of Science ) . DOI : 10.1126 / science. aaa7864 . External links Find more aboutSaharaat Wikipedia 's sister projects
Definitions from Wiktionary Media from Wikimedia Commons Travel guide from Wikivoyage About Sahara subsurface hydrology and planned usage of the aquifers World
deserts Desert Desertification List of deserts List of deserts by area Africa Algerian Bayuda Blue Chalbi Danakil Djurab Eastern Ferlo Farafra ( White )
Kalahari Libyan Moçâmedes Namib Nubian Nyiri Owami Richtersveld Sahara Tanezrouft Ténéré Western Asia Ad - Dahna Akshi Arabian Aral Karakum Aralkum Badain Jaran
Betpak - Dala Cholistan Dasht - e Kavir Dasht - e Khash Dasht - e Leili Dasht - e Loot Dasht - e Margo Dasht - e Naomid
</item 10>

<item 11>
Sahara
Without proper rendering support , you may see question marks , boxes , or other symbols . Play media This video over the Sahara and the Middle East was taken
by the crew of Expedition 29 on board the International Space Station . Tadrart Acacus desert in western Libya , part of the Sahara . The top image shows the
Safsaf Oasis on the surface of the Sahara . The bottom ( using radar ) is the rock layer underneath , revealing black channels cut by the meandering of an
ancient river that once fed the oasis . The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and
the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of
China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
</item 11>

<item 12>
The Sahara spans much of North Africa, from the Red Sea and Mediterranean to the Atlantic, bounded south by the Sahel. It excludes the Mediterranean coast’s
fertile belt, Atlas Mountains, and Nile Valley. Its regions include western Sahara, Ahaggar, Tibesti, Aïr, Ténéré, and Libyan Desert. Over roughly 41,000-year
cycles, Earth’s axial precession shifts the monsoon, alternating the Sahara between desert and savanna; it is expected to green again
</item 12>

<item 13>
The Sahara, the world’s largest hot desert, covers about 9.2 million km² across North Africa, from the Atlantic and Mediterranean to the Sahel. Its rocky
plateaus, dunes, mountains, salt flats and oases support sparse, regionally varied life. Orbital and monsoon shifts have repeatedly transformed it between
desert and “Green Sahara”; it became persistently arid around 4,200 BCE. Peoples including Berbers and Tuareg adapted through pastoralism, oasis
</item 13>

<item 14>
Sahara
The southern limit of the Sahara is indicated botanically by the southern limit of Cornulaca monacantha ( a drought - tolerant member of the Chenopodiaceae ) ,
or northern limit of Cenchrus biflorus , a grass typical of the Sahel . According to climatic criteria , the southern limit of the Sahara corresponds to the 150
mm ( 5.9 in ) isohyet of annual precipitation ( this is a long - term average , since precipitation varies annually ) . Important cities located in the Sahara
include Nouakchott , the capital of Mauritania ; Tamanrasset , Ouargla , Béchar , Hassi Messaoud , Ghardaïa , and El Oued in Algeria ; Timbuktu in Mali ; Agadez
in Niger ; Ghat in Libya ; and Faya - Largeau in Chad . Climate The Sahara is the world 's largest low - latitude hot desert . The area is located in the horse
latitudes under the subtropical ridge , a significant belt of semi-permanent subtropical warm - core high pressure where the air from upper levels of the
troposphere tends to sink towards the ground .
</item 14>

<item 15>
Sahara
Contents ( hide ) 1 Geography 2 Climate 2.1 Temperature 2.2 Precipitation 2.3 Desertification and prehistoric climate 2.3. 1 Evidence for cycles 3 Ecoregions 4
Flora and fauna 5 History 5.1 Kiffians 5.2 Tenerians 5.3 Tashwinat Mummy 5.4 Nubians 5.5 Egyptians 5.6 Phoenicians 5.7 Greeks 5.8 Urban civilization 5.9 Berbers
5.10 Islamic expansion 5.11 Ottoman Turkish era 5.12 European colonialism 5.13 Breakup of the empires and afterwards 6 People and languages 7 See also 8
References 9 Bibliography 10 External links Geography A geographical map of Africa , showing the ecological break that defines the Saharan area . An oasis in
the Ahaggar Mountains . Oases support some life forms in extremely arid deserts .
</item 15>

<item 16>
The Sahara, also called the Great Desert, is a desert biome covering about 9.2 million km² across Algeria, Chad, Egypt, Libya, Mali, Mauritania, Morocco, Niger,
Sudan, and Tunisia. It stretches roughly 4,800 km east–west and 1,800 km north–south. Its highest point is Emi Koussi (3,415 m); its lowest is the Qattara
Depression (−133 m). The article contains Arabic text.
</item 16>

<item 17>
Sahara
See also Arid Lands Information Network List of deserts List of deserts by area Neolithic Subpluvial Sahara Conservation Fund Sahara Sea Saharan explorers
References Jump up ^ `` Largest Desert in the World '' . Retrieved 30 December 2011 . Jump up ^ Cook , Kerry H. ; Vizy , Edward K. ( 2015 ) . `` Detection and
Analysis of an Amplified Warming of the Sahara Desert '' . Journal of Climate. 28 : 6560 . doi : 10.1175 / JCLI - D - 14 - 00230.1 . Jump up ^ `` Sahara . ''
Online Etymology Dictionary . Douglas Harper , Historian . Retrieved 25 June 2007 . Jump up ^ `` English - Arabic online dictionary '' . Online.ectaco.co.uk. 28
December 2006 . Retrieved 12 June 2010 . Jump up ^ Wehr , Hans ( 1994 ) . A Dictionary of Modern Written Arabic ( Arabic - English ) ( 4th ed . ) . Wiesbaden :
Otto Harrassowitz . p. 589 .
</item 17>

<item 18>
The excerpt outlines a Sahara article covering its geography, climate, ecological regions, plants and animals, history, peoples, languages, and references. It
notes that the Sahara is defined by an ecological boundary in Africa and that mountain oases, such as those in the Ahaggar Mountains, support life in the
extremely arid desert.
</item 18>

<item 19>
The Sahara, whose name derives from Arabic for “desert,” is the world’s largest hot desert and third largest overall. It spans about 9.2 million km² (31% of
Africa), across ten countries and Western Sahara. Mostly rocky plateaus, it also contains sand seas with dunes over 180 m high. Oases sustain life; radar
beneath Safsaf Oasis reveals channels of an ancient river. Saharan dust storms can carry huge plumes across the Atlantic.
</item 19>

<item 20>
Sahara
The desert comprises much of North Africa , excluding the fertile region on the Mediterranean Sea coast , the Atlas Mountains of the Maghreb , and the Nile
Valley in Egypt and Sudan . It stretches from the Red Sea in the east and the Mediterranean in the north to the Atlantic Ocean in the west , where the landscape
gradually changes from desert to coastal plains . To the south , it is bounded by the Sahel , a belt of semi-arid tropical savanna around the Niger River valley
and the Sudan Region of Sub-Saharan Africa . The Sahara can be divided into several regions including : the western Sahara , the central Ahaggar Mountains , the
Tibesti Mountains , the Aïr Mountains , the Ténéré desert , and the Libyan Desert . For several hundred thousand years , the Sahara has alternated between
desert and savanna grassland in a 41,000 year cycle caused by changes ( `` precession '' ) in the Earth 's axis as it rotates around the sun , which change the
location of the North African Monsoon . It is next expected to become green in about 15,000 years ( 17,000 AD ) .
</item 20>
=== END ITEM id=f267ca89b0aebdff ===

=== ITEM id=36552ceda841b9af ===
Gold sentences and facts:
Sentence 0: Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
  Fact 0.0: Race to Nowhere is a 2009 documentary film.
  Fact 0.1: Race to Nowhere was written by Maimone Attia.
  Fact 0.2: Race to Nowhere was directed by Vicki Abeles.
  Fact 0.3: Race to Nowhere was directed by Jessica Congdon.
Sentence 1: SlamNation is a documentary film by director Paul Devlin.
  Fact 1.0: SlamNation is a documentary film.
  Fact 1.1: SlamNation was directed by Paul Devlin.
Sentence 2:  The film follows the National Poetry Slam in Portland, Oregon.
  Fact 2.0: SlamNation follows the National Poetry Slam.
  Fact 2.1: The National Poetry Slam is in Portland, Oregon.

Retrieved items:
<item 1>
Gasland
Gasland is a 2010 American documentary written and directed by Josh Fox.

 Nominated for an Academy Award for Best Documentary in 2011, the film focuses on communities in the United States affected by natural gas drilling and,
specifically, a method of horizontal drilling into shale formations known as hydraulic fracturing.

 The film was a key mobilizer for the anti-fracking movement, and "brought the term 'hydraulic fracturing' into the nation's living rooms" according to "The New
York Times".

 The film was nominated for the Academy Award for Best Documentary Feature.
</item 1>

<item 2>
Beyond This Place (2010 film)
Beyond This Place (2010) is a documentary film directed by Kaleo La Belle, screened at a number of film festivals.

 In it, La Belle reunites with his biological father Cloud Rock La Belle, a charismatic figure who was largely absent from his life.

 The film deals, in a personal and intimate way, with issues of parenting, issues of freedom versus responsibility, and with the aging of the 60's generation.
</item 2>

<item 3>
SlamNation
SlamNation is a documentary film by director Paul Devlin.

 The film follows the National Poetry Slam in Portland, Oregon.
</item 3>

<item 4>
This Is the Life (2008 film)
This is the Life is a 2008 documentary film directed by Ava DuVernay, which chronicles the alternative hip hop movement that flourished in 1990s Los Angeles and
its legendary center, the Good Life Cafe.
</item 4>

<item 5>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 5>

<item 6>
Traceroute (film)
Traceroute is a 2016 Austrian/American documentary film directed by Johannes Grenzfurthner.

 The autobiographical documentary and road movie deals with the history, politics and impact of nerd culture.

 Grenzfurthner calls his film a "personal journey into the uncharted depths of nerd culture, a realm full of dangers, creatures and more or less precarious
working conditions", an attempt to "chase the ghosts of nerddom's past, present and future."

 The film was co-produced by art group monochrom and Reisenbauer Film.

 It features music by Kasson Crooker, Hans Nieswandt, and many others.
</item 6>

<item 7>
Bukowski (1973 film)
Bukowski is a 1973 documentary film produced by Taylor Hackford and directed by Richard Davies that follows Los Angeles poet Charles Bukowski to San Francisco
for a poetry reading.

 The full 60-minute documentary begins with footage of Bukowski in his Los Angeles home and neighborhood as he discusses his history as a postal worker as well
as his approach to and perspective on poetry.

 The film then shows him flying with Linda King to San Francisco for the poetry reading followed by interactions with attendees after the show.

 One night the window of his room is broken during a fight between some guests and then a fight between Charles and Linda causes her to leave.

 Interviews follow with Liza and Linda about their relationship with Charles.

 Bukowski is shown betting at the track and explaining his betting strategy.
</item 7>

<item 8>
Race to Nowhere
Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
</item 8>

<item 9>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 9>

<item 10>
Unchained Memories
Unchained Memories is a 2003 documentary film about the stories of former slaves interviewed during the 1930s as part of the Federal Writers' Project and
preserved in the WPA Slave Narrative Collection.

 This HBO film interpretation directed by Ed Bell and Thomas Lennon is a compilation of slave narratives, narrated by actors, emulating the original
conversation with the interviewer.

 The slave narratives may be the most accurate in terms of the everyday activities of the enslaved, serving as personal memoirs of more than two thousand former
slaves.

 The documentary depicts the emotions of the slaves and what they endured.

 The "Master" had the opportunity to sell, trade, or kill the enslaved, for retribution should one slave not obey.
</item 10>

<item 11>
Paperback Dreams
Paperback Dreams is a 2008 television documentary film about the fate of bookstores in the new economy, that was part of the KQED (San Francisco's PBS station)
documentary film series, "Truly CA".

 It is "the story of two landmark independent bookstores and their struggle to survive.

 The film follows Andy Ross, owner of Cody's Books, and Clark Kepler, owner of Kepler's Books, over the course of two tumultuous years in the book business."
</item 11>

<item 12>
Rick Ray
Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.

 His documentary "Lynching Charlie Lynch", about the trials of former medical marijuana dispensary owner Charles C. Lynch, premiered at the 2011 San Luis Obispo
International Film Festival on March 9.
</item 12>

<item 13>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 13>

<item 14>
Poetry in Motion (film)
Poetry in Motion is a 1982 Canadian documentary film directed by Ron Mann featuring contemporary North American poetry and music.

 Featured are some of the Black Mountain poets, Beats, minimalist poets, and avant-garde poets.

 It was released in theaters, later being distributed on VHS, LaserDisc, and DVD.

 An extended CD-ROM version was also released.
</item 14>

<item 15>
Alice Walker: Beauty in Truth
Alice Walker: Beauty in Truth is a documentary film directed by Pratibha Parmar, made by Kali Films production company.

 The film follows the life of the Pulitzer Prize-winning author, poet and activist Alice Walker.

 Shooting began in May 2011.

 It was aired on the BBC on Monday July 8, 2013, and on PBS on February 7, 2014.
</item 15>

<item 16>
The Shame of a City
The Shame of a City is a 2006 feature-length documentary, which premiered at the Philadelphia Film Festival.

 Filmmaker Tigre Hill chronicles the 2003 Philadelphia mayoral race between Democrat incumbent mayor John Street and Republican challenger Sam Katz.

 Early polls showed Katz with a small lead in this predominantly Democratic city but twenty-seven days before the election, an FBI bug was found in the mayor’s
office.

 The discovery at first seemed like a death knell to the Street campaign and a near certain victory for Katz.

 Yet this prediction was proven wrong when Street and his supporters successfully polarized the campaign by leveling accusations of instituational racial
prejudice and playing on historical skepticism of the Republican-controlled federal government.

 As a result, Street won re-election by a sixteen-point margin.
</item 16>

<item 17>
The End of America (film)
The End of America is a 2008 documentary film directed by Annie Sundberg and Ricki Stern, adapted from Naomi Wolf's 2007 book, "".

 The film analyzes policy changes made during the Bush Administration, and makes the case that these changes threaten American democracy.
</item 17>

<item 18>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 18>

<item 19>
The Betrayal – Nerakhoon
The Betrayal — Nerakhoon is a 2008 documentary film directed by Ellen Kuras and Thavisouk Phrasavath.
</item 19>

<item 20>
We Are Poets
We Are Poets is a documentary film directed by Daniel Lucchesi and Alex Ramseyer-Bache.

 It follows six young poets from Leeds Young Authors performance poetry group in Leeds on their visit to the international Poetry Slam Competition in Washington
D.C, United States.

 It premièred at Europe's largest Documentary Film festival - Doc/Fest in Sheffield's Showroom Cinema on 11 June 2011, where it won the coveted Sheffield Youth
Jury Award.
</item 20>
=== END ITEM id=36552ceda841b9af ===

=== ITEM id=55da2b9a3ec77ec7 ===
Gold sentences and facts:
Sentence 0:  She was also a member of a secret society composed exclusively of Cheyenne women.
  Fact 0.0: The woman in question was also a member of a secret society.
  Fact 0.1: The secret society was composed exclusively of Cheyenne women.
Sentence 1: Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the Council of Forty-four.
  Fact 1.0: Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance.
  Fact 1.1: The other central institution of traditional Cheyenne Indian tribal governance is the Council of Forty-four.

Retrieved items:
<item 1>
Chief Dull Knife College
Chief Dull Knife College (originally Dull Knife Memorial College) is a small, open-admission, Native American tribal community college and land grant
institution.

 Located on the Northern Cheyenne Indian Reservation, in the city of Lame Deer, it has a current enrollment of about 141 students.

 On average, more than half of its graduates move on to four-year colleges.
</item 1>

<item 2>
Concho Indian Boarding School
Concho Indian Boarding School (also known as the Cheyenne-Arapaho Boarding School at Concho or Concho Indian School and home to the Concho Demonstration School)
was a boarding school for members of the Cheyenne and Arapaho Tribes and later opened to other Native American students.

 It existed from 1909 to 1983.

 It was located in central Oklahoma, approximately 1 mile south of Concho, Oklahoma and 4 miles north of El Reno, Oklahoma.

 The name of the town and school is the Spanish word for "shell" and was named for the Indian agent, Charles E. Shell.
</item 2>

<item 3>
Idaho v. Coeur d'Alene Tribe of Idaho
Idaho v. Coeur d'Alene Tribe of Idaho, 521 U.S. 261 (1997), was a United States Supreme Court case in which the Court held that the Coeur d'Alene Tribe could
not maintain an action against the state of Idaho to press its claim to Lake Coeur d'Alene due to the state's Eleventh Amendment immunity from suit,
notwithstanding the exception recognized in "Ex parte Young".

 The case was an important precedent for aboriginal title in the United States and sovereign immunity in the United States.
</item 3>

<item 4>
Ugly Way
Ugly Way (also known as Ghost Way) is a healing rite used by Native Americans to cure sickness caused by ghosts, demons, and other evil spirits.

 It is part of the way between Hózhó and Hocho, Order and Chaos.

 Early Christian missionaries linked it to the War in Heaven or the forces of good and evil, but it has more similarities to eastern concepts, for example yin
and yang.
</item 4>

<item 5>
Eugene Little Coyote
Eugene Little Coyote was the president of the Northern Cheyenne Indian Reservation from 2004 to 2007.

 He was elected in November 2004, defeating the incumbent president, Geri Small.

 However, after a conflict with reservation vice president Rick Wolfname that began in July 2007 escalated, the Northern Cheyenne tribal council declared that
it would oust Little Coyote as the tribe's president.

 Little Coyote was forcibly removed from office and arrested for trespassing in the tribal office building on December 28, 2007.

 It is worth noting that the move by the tribal council to remove Little Coyote from office was deemed unconstitutional and void by the Northern Cheyenne
Constitutional Court.

 The Constitutional Court was however overruled by Bureau of Indian Affairs' regional director Ed Parisian, and later the Assistant Secretary of Indian Affairs
Carl J. Artman.

 Their involvement in this matter set a historical precedence of the BIA directly meddling with tribal governments.
</item 5>

<item 6>
Lucille Watahomigie
Lucille Watahomigie (born 1945 in Valentine, Arizona) is a Hualapai educator and linguist and native speaker of the Hualapai language.

 After receiving her bachelor's degree in elementary education from Northern Arizona University, she returned to the Hualapai community of Peach Springs and
became a teacher at the Peach Springs School.

 She went on to receive her master's degree at the University of Arizona, where she then worked as a professor for three years before returning to the Hualapai
Nation in 1975 to found the Hualapai bilingual and bicultural education program in response to community demand.

 In 1982, she co-authored the first full reference grammar of her language, "Hualapai Reference Grammar", as well as a dictionary, and was instrumental in
developing a practical orthography for Hualapai.

 In 1987, she founded the American Indian Language Development Institute at the University of Arizona, resulting in the linguistic training of many indigenous
language educators and promoting the development and revitalization of native languages in Arizona and throughout the country.
</item 6>

<item 7>
Lean Bear
Lean Bear (Cheyenne name Awoninahku, 1813–1864), alternatively translated as Starving Bear, was a Cheyenne peace chief.

 He was a member of the Council of Forty-four, a tribal governance devoted to maintaining peace with encroaching United States settlers.

 Lean Bear's most notable peace deals include the Treaty of Fort Wise and a meeting with US President Abraham Lincoln.

 His work towards peace between his people and the American settlers in the Southern Plains were cut short when he was murdered by the 1st Colorado Cavalry
Regiment and violent retaliations ensued.
</item 7>

<item 8>
Cheyenne military societies
Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the Council of Forty-four.

 While council chiefs are responsible for overall governance of individual bands and the tribe as a whole, the headmen of military societies are in charge of
maintaining discipline within the tribe, overseeing tribal hunts and ceremonies, and providing military leadership.

 Historically, council chiefs selected which of the six military societies would assume these duties; after a period of time on-duty, the chiefs would select a
different society to take up the duties.
</item 8>

<item 9>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 9>

<item 10>
Executive Order 13175
Executive Order 13175, "Consultation and Coordination with Indian Tribal Governments," was issued by U.S. President Bill Clinton on November 6, 2000.

 This executive order required federal departments and agencies to consult with Indian tribal governments when considering policies that would impact tribal
communities.

 Executive Order 13175 reiterated the federal government's previously acknowledged commitment to tribal self-government and limited autonomy.
</item 10>

<item 11>
Hanbys Corner, Delaware
The last Hanby to occupy the property, Albert T. Hanby (1881-1947), another son of Samuel, attended West Chester State College before getting his law degree
from Penn Law School.

 Albert became a Philadelphia lawyer and left his farm at Hanby's Corner to be used for the good of "all the children in Delaware".

 He and his wife created a foundation in 1945 to protect the property from further development.

 Today the YMCA operates their Hanby Camp there, and the trust provide scholarships for kids who might not otherwise be able to attend.

 In 2007 that support was over $70,000.
</item 11>

<item 12>
Lame Deer, Montana
Lame Deer (Meaveʼhoʼeno in Cheyenne) is a census-designated place (CDP) in Rosebud County, Montana.

 The community is named after Miniconjou Lakota chief Lame Deer, who was killed by the U.S. Army in 1877 under a flag of truce south of the town.

 It is the tribal and government agency headquarters of the Northern Cheyenne Indian Reservation.

 This is the location of the Chief Dull Knife College and the annual Northern Cheyenne Powwow.
</item 12>

<item 13>
Northern Cheyenne Indian Reservation
The Northern Cheyenne Indian Reservation (Tsėhéstáno in Cheyenne, formerly named the Tongue River Indian Reservation) is home of the federally recognized
Northern Cheyenne Tribe.

 Located in southeastern Montana, the reservation is approximately 444,000 acres in size and home to approximately 5,000 Cheyenne people.

 The tribal and government headquarters are in Lame Deer, which is also the home of the annual Northern Cheyenne Pow wow.

 The reservation is bounded on the east by the Tongue River and on the west by the Crow Reservation.

 There are small parcels of non-contiguous off-reservation trust lands in Meade County, South Dakota, northeast of the city of Sturgis.

 Its timbered ridges that extend into northwestern South Dakota are part of Custer National Forest and it is approximately 40 mi east of the site of the 1876
Battle of the Greasy Grass (known to most Americans as the Battle of the Little Bighorn).
</item 13>

<item 14>
Council of Forty-four
The Council of Forty-four was one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the military societies such
as the Dog Soldiers.

 The influence of the Council of Forty-four waned in the face of internal conflict among the Cheyenne about Cheyenne policy toward encroaching white settlers on
the Great Plains, and was dealt a severe blow by the Sand Creek Massacre.
</item 14>

<item 15>
Cayuga people
The Cayuga people (Cayuga: "Guyohkohnyo" or "Gayogohó:no’", "People of the Great Swamp") was one of the five original constituents of the Haudenosaunee
(Iroquois), a confederacy of Native Americans in New York.

 The Cayuga homeland lay in the Finger Lakes region along Cayuga Lake, between their league neighbors, the Onondaga to the east and the Seneca to the west.

 Today Cayuga people belong to the Six Nations of the Grand River First Nation in Ontario, and the federally recognized Cayuga Nation of New York and the
Seneca-Cayuga Tribe of Oklahoma.
</item 15>

<item 16>
Indian National Council
The Indian National Council was an organisation founded in December 1941 in Bangkok by Indian Nationalists residing in Thailand.

 The organisation was founded from the Thai-Bharat Cultural Lodge on 22 December 1941.

 The founding president of the Council was Swami Satyananda Puri, along with Debnath Das as the founding secretary.

 Along with the Indian Independence League, it came to be one of the two prominent Indian associations that corresponded with I Fujiwara's F Kikan on the scopes
of Japanese assistance to the Indian movement.
</item 16>

<item 17>
McIntosh County Seat War
The McIntosh County Seat War was a dispute in Oklahoma over the location of the McIntosh County seat that took place between 1907 and 1909.

 Following a pair of elections that resulted in the town of Checotah being designated as the new county seat, the people of Eufaula refused to hand over the
county records.

 As a result, a group of heavily armed men from Chectotah attempted to seize the records, but were forced to surrender during the gunbattle that ensued.

 One year later, after another close election, Eufaula became the permanent county seat.
</item 17>

<item 18>
Achomawi
In anthropology, Achomawi (also Achumawi, Ajumawi and Ahjumawi) are the northerly nine (out of eleven) bands of the Pit River tribe of Native Americans who
lived in what is now northeastern California in the United States.

 These nine autonomous bands (also called "tribelets") of the Pit River Indians spoke various dialects of one common language, and the other two bands spoke
dialects of a related language, called Atsugewi.

 The name "Achomawi" means river dwelling (from ajumma, "river") and the band historically inhabited the Fall River Valley and the Pit River from the south end
of Big Valley Mountains, westerly to Pit River Falls.
</item 18>

<item 19>
Ehyophsta
Ehyophsta (Cheyenne for "Yellow-Haired Woman") was a Cheyenne woman.

 She was the daughter of Stands-in-the-Timber who died in 1849, and she was the niece of Bad Faced Bull.

 She fought in the Battle of Beecher Island in 1868, and also fought the Shoshone that same year, where she counted coup against one enemy and killed another.

 She fought the Shoshone again in 1869.

 She was also a member of a secret society composed exclusively of Cheyenne women.

 She died in 1915.
</item 19>

<item 20>
Cheyenne
The Cheyenne ( ) are one of the Indigenous peoples of the Great Plains and their language is of the Algonquian language family.

 The Cheyenne comprise two Native American tribes, the Só'taeo'o or Só'taétaneo'o (more commonly spelled as Suhtai or Sutaio) and the Tsétsêhéstâhese (also
spelled Tsitsistas).

 These tribes merged in the early 19th century.

 Today, the Cheyenne people are split into two federally recognized Nations: the Southern Cheyenne, who are enrolled in the Cheyenne and Arapaho Tribes in
Oklahoma, and the Northern Cheyenne, who are enrolled in the Northern Cheyenne Tribe of the Northern Cheyenne Indian Reservation in Montana.
</item 20>
=== END ITEM id=55da2b9a3ec77ec7 ===

=== ITEM id=d5f3d6de73e15ab9 ===
Gold sentences and facts:
Sentence 0:  is a board game created by Glenn Drover and published by Eagle Games in 2003.
  Fact 0.0: The board game in this sentence was created by Glenn Drover.
  Fact 0.1: The board game in this sentence was published by Eagle Games in 2003.
Sentence 1: Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.
  Fact 1.0: Can't Stop is a board game designed by Sid Sackson.
  Fact 1.1: Can't Stop was originally published by Parker Brothers in 1980.
  Fact 1.2: Can't Stop was long out of print in the United States.

Retrieved items:
<item 1>
Alhambra (board game)
Alhambra (German: Der Palast von Alhambra , literally "The Palace of the Alhambra") is a 2003 tile-based German-style board game designed by Dirk Henn.

 It was originally published in Germany by Queen Games in a language-interdependent version; an English-specific version was released in North America by the
now-defunct Überplay.

 The game is an Arabian-themed update, set during the construction of the Alhambra palace in 14th century Granada, of the 1998 stock trading board game "Stimmt
So!"

, which in turn was an update of the 1992 mafia influence board game "Al Capone"; the original version was subsequently released as "".
</item 1>

<item 2>
Crash (card game)
Crash is a British card game extension of Nine-card Brag.

 In Crash, there is no betting, as in Brag, but rather players aim to reach a total of 11 points, gained over successive deals.
</item 2>

<item 3>
Castle Ravenloft Board Game
Castle Ravenloft Board Game is a 2010 board game published by Wizards of the Coast.

 It was the first game released in the Dungeons & Dragons Adventure System board game series.
</item 3>

<item 4>
Attack! (board game)
Attack!

 is a board game created by Glenn Drover and published by Eagle Games in 2003.

 It is a light war game that is midway between "Risk" and "Axis and Allies" in complexity.

 The game is loosely set in the 1930s and includes plastic pieces featuring tanks, planes, infantry, and artillery.

 "Attack!"

 won the Origins Award for "Best Historical Game 2003".
</item 4>

<item 5>
Can't Stop (board game)
Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.

 It was reprinted by Face 2 Face Games in 2007.

 An iOS version was developed by Playdek and released in 2012.

 The goal of the game is to "claim" (get to the top of) three of the columns before any of the other players can.

 But the more that the player risks rolling the dice during a turn, the greater the risk of losing the advances made during that turn.
</item 5>

<item 6>
Uncle Wiggily (board game)
Uncle Wiggily Game is a track board game based on a character in a series of children's books by American writer Howard Roger Garis.

 The game is of the "racing" variety in the style of the European "Goose Game".

 Players advance along the track from Uncle Wiggily's Bungalow to Dr. Possum's House.

 There is no optimal strategy involved as play entirely rests upon a random drawing of the cards.

 The game was first published by Milton Bradley in 1916 and has seen several editions with minor modifications over the years.

 "Uncle Wiggily" remains one of the first and favorite games of childhood, and, with "Candy Land", is considered a classic juvenile American board game.
</item 6>

<item 7>
Atari Corporation
Atari Corporation was an American manufacturer of computers and video game consoles from 1984 to 1996.

 Atari Corp. was founded in July 1984 when Warner Communications sold the home computing and game console divisions of Atari, Inc. to Jack Tramiel.

 Its chief products were the Atari ST, , Atari 7800, Atari Lynx, and Atari Jaguar.

 The company reverse merged with JTS Inc. in 1996, becoming a small division, which itself closed when JTS liquidated the IP to Hasbro Interactive in 1998.
</item 7>

<item 8>
Kolejka (game)
Kolejka ( ; Polish for "queue" or "line (of people)") is a board game designed by Karol Madaj and launched in February 2011 by Poland's Institute of National
Remembrance.

 It was designed to teach young generations about the hardships under communism (1945–1989), particularly the difficulty of acquiring consumer goods in the
shortage economy.

 The game has been described as inspired by "Monopoly".
</item 8>

<item 9>
Kill Doctor Lucky
Kill Doctor Lucky is a humorous board game designed by James Ernest and released in 1996 by Cheapass Games.

 In 1998, "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".
</item 9>

<item 10>
Plaid Hat Games
Plaid Hat Games is a United States-based board game studio.

 Plaid Hat Games was founded in 2009.

 Board game designer Colby Dauch formed a board game publishing company in order to release the companies first game, Summoner Wars.
</item 10>

<item 11>
Diplomacy (game)
Diplomacy is a strategic board game created by Allan B. Calhamer in 1954 and released commercially in 1959.

 Its main distinctions from most board wargames are its negotiation phases (players spend much of their time forming and betraying alliances with other players
and forming beneficial strategies) and the absence of dice and other game elements that produce random effects.

 Set in Europe before the beginning of World War I, "Diplomacy" is played by two to seven players, each controlling the armed forces of a major European power
(or, with fewer players, multiple powers).

 Each player aims to move his or her few starting units and defeat those of others to win possession of a majority of strategic cities and provinces marked as
"supply centers" on the map; these supply centers allow players who control them to produce more units.
</item 11>

<item 12>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 12>

<item 13>
Triomphe
Triomphe (French for triumph) is a card game dating from the late 15th century.

 It most likely originated in France or Spain (as triunfo) and later spread to the rest of Europe.

 When the game arrived in Italy, it shared a similar name with the pre-existing game and deck known as "trionfi" (tarot).

 While trionfi has a fifth suit that acts as permanent trumps, triomphe randomly selects one of the existing four suits as trumps.

 Another common feature of this game is the robbing of the stock.

 Triomphe became so popular that during the 16th century the earlier game of trionfi was gradually renamed tarocchi, tarot, or tarock.

 This game is the origin of the English word "trump" and is the ancestor of many trick-taking games like Euchre (via Écarté) and Whist (via Ruff and Honours).
</item 13>

<item 14>
King Kong Escapes
King Kong Escapes (released in Japan as Counterattack of King Kong (キングコングの逆襲 , Kingu Kongu no Gyakushū ) , is a 1967 Japanese-American science-fiction "kaiju"
film featuring King Kong, co-produced by Toho and Rankin/Bass.

 The film is directed by Ishiro Honda with special effects by Eiji Tsuburaya and stars Rhodes Reason, Linda Miller, Akira Takarada, Mie Hama, Eisei Amamoto,
with Haruo Nakajima as King Kong and Yū Sekida as Mechani-Kong and Gorosaurus.

 The film was a loose adaptation of the Rankin/Bass Saturday morning cartoon series "The King Kong Show" and was the second and final Japanese-produced film
featuring King Kong.

 "King Kong Escapes" was released in Japan on July 22, 1967 and released in the United States on June 19, 1968.
</item 14>

<item 15>
Dungeons &amp; Dragons Basic Game
The Dungeons & Dragons Basic Game is an introductory version of "Dungeons & Dragons" ("D&D") role-playing game packaged in the form of a board game.

 The original game was released in 2004 by Wizards of the Coast and was designed by Jonathan Tweet, one of the "D&D" 3rd edition designers.

 A new version of this game was released in September 2006.
</item 15>

<item 16>
Egyptian Ratscrew
Egyptian Ratscrew (also known as Egyptian Ratkiller, Egyptian War, and by other names) is a card game of the matching family of games.

 The game is similar to the 19th century British card game Beggar-My-Neighbour, with the added concept of "slapping" cards when certain combinations are played,
similar to and perhaps borrowed from Slapjack.
</item 16>

<item 17>
Simultaneous action selection
Simultaneous action selection, or SAS, is a game mechanic that occurs when players of a game take action (such as moving their pieces) at the same time.

 An example of a game that uses this type of movement is the game Diplomacy.

 Typically, a "secret yet binding" method of committing to one's move is necessary, so that as players' moves are revealed and implemented, others do not change
their moves in light of the new information.

 Thus, in Diplomacy, players write down their moves and then reveal them simultaneously.

 Because no player gets the first move, this potentially arbitrary source of advantage is not present.

 It is also possible for simultaneous movement games to proceed relatively quickly, because players are acting at the same time, rather than waiting for their
turn.

 Simultaneous action selection is easily implemented in card games such as Apples to Apples in which players simply select cards and throw them face-down into
the center.
</item 17>

<item 18>
GURPS Basic Set
GURPS Basic Set is a hard-bound two volume set written by Steve Jackson, Sean M. Punch, and David L. Pulver.

 The first edition "GURPS Basic Set" was published in 1986.
</item 18>

<item 19>
Crazy Castle (series)
The "Crazy Castle" series is an action-puzzle game series created by Kemco and released on the Famicom Disk System, NES, Game Boy, Game Boy Color and Game Boy
Advance.

 It stars different popular cartoon characters, most notably the Warner Bros. cartoon character, Bugs Bunny, and the Walt Disney cartoon character, Mickey
Mouse.
</item 19>

<item 20>
TriBond
TriBond is a board game that has sold over 3 million copies in 14 countries since its release in 1990.

 It requires players to determine a common bond between three subjects.

 It follows in the tradition of "Trivial Pursuit", "Outburst" and other adult boardgames that require a wide range of knowledge but "TriBond" requires some
problem solving ability as well.
</item 20>
=== END ITEM id=d5f3d6de73e15ab9 ===
