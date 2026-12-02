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

=== ITEM id=dec4467191b239f6 ===
Gold sentences and facts:
Sentence 0: Hotel barge Bed and breakfast Botel Boutique hotel Bunkhouse
  Fact 0.0: Hotel barge is one of the listed terms.
  Fact 0.1: Bed and breakfast is one of the listed terms.
  Fact 0.2: Botel is one of the listed terms.
  Fact 0.3: Boutique hotel is one of the listed terms.
  Fact 0.4: Bunkhouse is one of the listed terms.

Retrieved items:
<item 1>
Category:Hotel types
Category : Hotel types - wikipedia Help Category : Hotel types Jump to : navigation , search Wikimedia Commons has media related to Hotels by type . The main
article for this category is Hotel . Pages in category `` Hotel types '' The following 40 pages are in this category , out of 40 total . This list may not
reflect recent changes ( learn more ) .
</item 1>

<item 2>
The Stanley Hotel
Main building ( edit ) The floor plan of the main hotel building was laid out to accommodate the various activities popular with the American upper class at the
turn of the twentieth century and the spaces are decorated accordingly . The music room , for instance , with its cream - colored walls ( originally green and
white ) , large windows and fine , classical plaster - work was designed for letter - writing during the day and chamber music at night - cultured pursuits
perceived as feminine . On the other hand , the smoking lounge ( today the Piñon Room ) and adjoining billiard room , with their dark stained - wood elements
and granite fireplace were designated for enjoyment by male guests . Stanley himself , having been raised in a Protestant household in the tee - totaling State
of Maine and having recovered from a serious lung disease , did not smoke cigars or drink alcohol , but these were essential after - dinner activities for most
men at the time . Billiards , however , was among Stanley 's most cherished pastimes . The layout was also determined by air circulation .
</item 2>

<item 3>
Bed
Some inexpensive hostels provide bunk beds for guests . Bunk beds are used for children in private homes . A loft bed is similar to a bunk bed , except there is
no lower bunk . This leaves space underneath for storage , other furniture , a desk etc . A captain 's bed ( also known as a `` captain bed '' , `` chest bed ''
, or `` cabin bed '' ) is a platform bed with drawers and storage compartments built in underneath . A camp bed ( also `` cot '' ) is a simple , temporary ,
portable bed used by armies and by campers . Cots are also used to provide a sleeping surface for refugees and other homeless people during disasters , floods ,
or other crises . A canopy bed is similar to a four poster bed , but the posts usually extend higher and are adorned or draped with cloth , sometimes completely
enclosing the bed . A curtained bed is a luxury bed with curtains . A daybed is a couch that is used as a seat by day and as a bed by night . Usually it has pop
up trundle which is used as bed in the night . A futon is a traditional style of Japanese bed using a mattress on a wooden frame .
</item 3>

<item 4>
Graph query row:
entity: Hotel types
relationship: PART_OF
related: Bed and breakfast
</item 4>

<item 5>
Graph query row:
entity: Hotel types
relationship: PART_OF
related: Apartment hotel
</item 5>

<item 6>
Dead Sea
Tourism and leisure Ein Bokek , a resort on the Israeli shore British mandate period A golf course named for Sodom and Gomorrah was built by the British at
Kalia on the northern shore . Israel The first major Israeli hotels were built in nearby Arad , and since the 1960s at the Ein Bokek resort complex . Israel has
15 hotels along the Dead Sea shore , generating total revenues of $291 million in 2012 . Most Israeli hotels and resorts on the Dead Sea are on a six -
kilometre ( 3.7 - mile ) stretch of the southern shore . Jordan Kempinski Hotel , one of the many hotels on the Jordanian shore On the Jordanian side , nine
international franchises have opened seaside resort hotels near the King Hussein Bin Talal Convention Center , along with resort apartments , on the eastern
shore of the Dead Sea . The 9 hotels have boosted the Jordanian side 's capacity to 2,800 rooms . On November 22 , 2015 , the Dead Sea panorama road was
included along with 40 archaeological locations in Jordan , to become live on Google Street View .
</item 6>

<item 7>
Ownership
This term is used to distinguish property that different from immovable property or immovables , such as land and buildings . This also means the direct owner
of the item ( s ) is in full control of them / it until either stolen , confiscated by law enforcement , or destroyed . Personal property may be classified in a
variety of ways ; such as goods , money , negotiable instruments , securities , and intangible assets including choses in action . Land ownership ( edit ) Main
article : Real estate Real estate or immovable property is a legal term ( in some jurisdictions ) that encompasses land along with anything permanently affixed
to the land , such as buildings . Real estate ( immovable property ) is often considered synonymous with real property , in contrast from personal property (
also sometimes called chattel or personalty ) . However , for technical purposes , some people prefer to distinguish real estate , referring to the land and
fixtures themselves , from real property , referring to ownership rights over real estate . The terms real estate and real property are used primarily in common
law , while civil law jurisdictions refer instead to immovable property .
</item 7>

<item 8>
Disney's Art of Animation Resort
TheDailyDisney.com . Retrieved June 6 , 2010 . ^ Jump up to : `` More details on Disney 's Art of Animation Resort '' . TheDisneyBlog.com . Retrieved June 10 ,
2010 . Jump up ^ `` Disney 's Art of Animation Resort Unveiled `` Disney Parks Blog '' . Disneyparks.disney.go.com . May 12 , 2010 . Retrieved June 6 , 2010 .
Jump up ^ `` First look at new Art of Animation Resort concept art and rooms shown at Destination D: Walt Disney World '' . Inside the Magic . External links (
edit ) Official website Art of Animation Photo Gallery at HanBan Photos Walt Disney World Resorts Location Deluxe Moderate Value Deluxe Villa / Disney Vacation
Club Magic Kingdom Resort Area Disney 's Contemporary Resort Disney 's Grand Floridian Resort & Spa Disney 's Polynesian Village Resort Disney 's Wilderness
Lodge None None Bay Lake Tower at Disney 's Contemporary Resort Disney 's Polynesian Villas & Bungalows The Villas at Disney 's Grand Floridian Resort & Spa
Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas &
</item 8>

<item 9>
Category:Hotel types
This list may not reflect recent changes ( learn more ) . Albergo Diffuso Apartment hotel Hotel barge Bed and breakfast Botel Boutique hotel Bunkhouse Capsule
hotel Caravanserai Casa particular Casino hotel Choultry Condo hotel Conference and resort hotels Eco hotel Extended stay hotel Flophouse Garden hotels Gasthaus
Guest house Heuhotel Holiday cottage Hostal Hostel Ice hotel Inn Love hotel Motel Patient hotel Pension ( lodging ) Pension hotel Pentahotels Pop - up hotel
Roadhouse ( facility ) Ryokan ( inn ) Serviced apartment Hotelship Stopping house Transit hotel Turbaza Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Category:Hotel_types&oldid=766350044 '' Categories : Hotels Talk Help About Wikipedia Azərbaycanca Deutsch Español
Euskara فارسی Français 한국어 Ido Magyar Polski Português Русский ไทย Türkçe اردو 中文 Edit links This page was last edited on 19 February 2017 , at 18 : 19 . About
Wikipedia
</item 9>

<item 10>
Disney's Art of Animation Resort
Floridian Resort & Spa Boulder Ridge Villas at Disney 's Wilderness Lodge Copper Creek Villas & Cabins at Disney 's Wilderness Lodge Epcot Resort Area Disney 's
Beach Club Resort Disney 's BoardWalk Inn Disney 's Yacht Club Resort Star Wars Hotel Disney 's Caribbean Beach Resort None Disney 's Beach Club Villas Disney
's BoardWalk Villas Disney Riviera Resort Animal Kingdom Resort Area Disney 's Animal Kingdom Lodge Disney 's Coronado Springs Resort Disney 's All - Star
Movies Resort Disney 's All - Star Music Resort Disney 's All - Star Sports Resort Disney 's Animal Kingdom Villas Disney Springs Resort Area None Disney 's
Port Orleans Resort - French Quarter Disney 's Port Orleans Resort - Riverside None Disney 's Old Key West Resort Disney 's Saratoga Springs Resort & Spa ESPN
Wide World of Sports Resort Area None None Disney 's Art of Animation Resort Disney 's Pop Century Resort None Campsites and cabins Disney 's Fort Wilderness
Resort & Campground Residental Golden Oak at Walt Disney World Resort Non-Disney Resorts B Resort & Spa Best Western Buena Vista Palace Doubletree Four Seasons
Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham
</item 10>

<item 11>
Bed
Couple adjustable beds also permit partners with different medical conditions to select a mattress positioning that best suits them . An air bed uses an air -
inflated mattress , sometimes connected to an electric air pump and having variable , firmness controls . The portable version of an air bed can also be rolled
up and packed ; so is meant for travel or temporary guest use . A bassinet is a bed specifically for newborns . A box - bed is a bed having the form of a large
box with wooden roof , sides , and ends , opening in front with two sliding panels or shutters ; often used in cottages in Scotland : sometimes also applied to
a bed arranged to fold up into a box . A brass bed has a frame constructed from brass . A brass - plated bed is a cheaper bed of iron with a thin covering of
brass , which with time peels off and the iron is exposed . A bunk bed is two or more beds one atop the other . Bunk beds are used for adults in military
barracks and in some ski lodges . Bunk beds are used for children and teens in summer camps . Some inexpensive hostels provide bunk beds for guests .
</item 11>

<item 12>
Disney's Art of Animation Resort
Four Seasons Hilton Holiday Inn Shades of Green Walt Disney World Dolphin Walt Disney World Swan Wyndham Coordinates : 28 ° 21 ′ 0.98 '' N 81 ° 32 ′ 54.59 '' W
﻿ / ﻿ 28.3502722 ° N 81.5484972 ° W ﻿ / 28.3502722 ; - 81.5484972 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Disney%27s_Art_of_Animation_Resort&oldid=799926127 '' Categories : Walt Disney World Hotels in Walt Disney World
Resort Hotel buildings completed in 2012 Hidden categories : Use mdy dates from September 2017 Coordinates on Wikidata Talk About Wikipedia Français Edit links
This page was last edited on 10 September 2017 , at 17 : 08 . About Wikipedia
</item 12>

<item 13>
Ownership
Types of owners ( edit ) In person ( edit ) Individuals may own property directly . In some societies only adult men may own property ; in other societies (
such as the Haudenosaunee ) , property is matrilinear and passed on from mother to the offspring . In most societies both men and women can own property with no
restrictions and limitations at all . Structured ownership entities ( edit ) Throughout history , nations ( or governments ) and religious organizations have
owned property . These entities exist primarily for other purposes than to own or operate property ; hence , they may have no clear rules regarding the
disposition of their property . To own and operate property , structures ( often known today as legal entities ) have been created in many societies throughout
history . The differences in how they deal with members ' rights is a key factor in determining their type . Each type has advantages and disadvantages derived
from their means of recognizing or disregarding ( rewarding or not ) contributions of financial capital or personal effort . Cooperatives , corporations ,
trusts , partnerships , and condominium associations are only some of the many varied types of structured ownership ; each type has many subtypes .
</item 13>

<item 14>
Ownership
Personal ownership - Assets and property belonging to an individual , also known as individual ownership . Common ownership - Assets and property that are held
in common by all members of society ( or non-ownership ) . Communal ownership - Property held in common by a commune ( see Communalism ) . Collective ownership
- Assets and property that belong to a collective body of people who control their use and collect the proceeds of their operation . Private ownership - A
subset of collective property whereby a collective group of owners ( such as shareholders ) own productive property that is used by employees , usually for the
purpose of generating a profit . Cooperative ownership - Property that is owned by those who operate and use it . Also referred to as social ownership . Types
of property ( edit ) Personal property ( edit ) Main article : Personal property Personal property is a type of property . In the common law systems personal
property may also be called chattels . It is distinguished from real property , or real estate . In the civil law systems personal property is often called
movable property or movables - any property that can be moved from one location or another .
</item 14>

<item 15>
Ownership
Property law Part of the common law series Types Real property Personal property Acquisition Gift Adverse possession Deed Conquest Discovery Accession Lost ,
mislaid , and abandoned property Treasure trove Bailment License Alienation Estates in land Allodial title Fee simple Fee tail Life estate Defeasible estate
Future interest remainder Concurrent estate Leasehold estate Condominiums Real estate Conveyancing Bona fide purchaser Torrens title Strata title Deeds
registration Estoppel by deed Quitclaim deed Mortgage Equitable conversion Action to quiet title Escheat Future use control Restraint on alienation Rule against
perpetuities Rule in Shelley 's Case Doctrine of worthier title Nonpossessory interest Easement Profit Usufruct Covenant Equitable servitude Related topics
Fixtures Waste Partition Practicing without a license Property rights Mineral rights Water rights prior appropriation riparian Lateral and subjacent support
Assignment Nemo dat Quicquid plantatur Conflict of property laws Blackacre Security deposit Other common law areas Contract law Tort law Wills , trusts and
estates Criminal law Evidence Ownership of property may be private , collective , or common , and the property may be of objects , land or real estate , or
intellectual property .
</item 15>

<item 16>
Disney's Art of Animation Resort
Theming ( edit ) The resort is designed `` with families in mind . '' It features four of Disney 's popular character themes : Cars , Finding Nemo , The Lion
King , and The Little Mermaid . Much like the other Disney Value Resorts , giant versions of various items are built around the hotel on each of the ten wings ,
such as a 35 - foot ( 11 m ) model of King Triton . In total , there are 1,984 rooms. of which 1,120 are family suites capable of housing up to six people ,
featuring living rooms and bedrooms . The remaining 864 sport the standard value layout . The resort has a total of ten buildings , as well as three themed
pools . Finding Nemo : The Finding Nemo section of the resort is themed with the ocean setting featured in the film , with underwater plant and animal
decorations throughout the buildings . This is the first area of the resort , which opened on May 31 , 2012 . Cars : The Cars section of the resort is themed
like the Cozy Cone Motel that has featured in the film .
</item 16>

<item 17>
Bed
A futon is a traditional style of Japanese bed using a mattress on a wooden frame . Futons are also available in a larger Western style which can fold halfway
for sitting . Futons were traditionally made with cotton , but in the 2000s , many futons include synthetic foam . A four poster bed is a bed with four posts ,
one in each corner , that support a tester . A hammock is a piece of suspended fabric or netting , used on ships and in some homes . A hideaway bed , invented
by Sarah E. Goode in response to the needs of apartment - dwellers , folds up into another piece of furniture , such as a shelf or desk , when not in use . A
hospital bed is specifically designed to facilitate convalescence , traditionally in a hospital or nursing facility , but increasingly in other settings , such
as a private residence . Hospital beds are typically adjustable , so that the head or feet can be raised or lowered . Modern hospital beds commonly have wheels
to assist in moderate relocation , but they are larger and generally more permanently placed than a trolley ( US : gurney ) .
</item 17>

<item 18>
Graph query row:
entity: Hotel types
relationship: PART_OF
related: Boutique hotel
</item 18>

<item 19>
Ownership
1 Liability for the group or for others in the group 2.2. 2 Sharing gains 2.2. 3 Sharing use 2.3 Ownership models 3 Types of property 3.1 Personal property 3.2
Land ownership 3.3 Corporations and legal entities 3.4 Intellectual property 3.5 Chattel slavery 4 Critical views 4.1 Modern Western views 4.2 Ownership society
5 See also 6 References History ( edit ) Over the millennia and across cultures , notions regarding what constitutes `` property '' and how it is treated
culturally have varied widely . Ownership is the basis for many other concepts that form the foundations of ancient and modern societies such as money , trade ,
debt , bankruptcy , the criminality of theft , and private vs. public property . Ownership is the key building block in the development of the capitalist socio
- economic system . Adam Smith stated that one of the sacred laws of justice was to guard a person 's property and possessions . Types of owners ( edit ) In
person ( edit ) Individuals may own property directly .
</item 19>

<item 20>
Ownership
picnic rest stops along highways ) or large such as national parks , highways , ports , and publicly owned buildings . Smaller examples of shared use include
common areas such as lobbies , entrance hallways and passages to adjacent buildings . One disadvantage of communal ownership , known as the Tragedy of the
Commons , occurs where unlimited unrestricted and unregulated access to a resource ( e.g. pasture land ) destroys the resource because of over-exploitation .
The benefits of exploitation accrue to individuals immediately , while the costs of policing or enforcing appropriate use , and the losses dues to over
exploitation , are distributed among many , and are only visible to these gradually . In a communist nation the means of production of goods would be owned
communally by all people of that nation ; the original thinkers did not specify rules and regulations . Ownership models ( edit ) State ownership - Assets that
a state or certain state agency has jurisdiction over in terms of use . Government ownership - Assets belonging to a body of government . Public property -
Assets owned by a government or state that are available for public use to all their constituents . Personal ownership - Assets and property belonging to an
individual , also known as individual ownership .
</item 20>
=== END ITEM id=dec4467191b239f6 ===

=== ITEM id=401b1250f99b9d11 ===
Gold sentences and facts:
Sentence 0: A noteworthy example of a trabeated system is in Volubilis , from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched style .
  Fact 0.0: A noteworthy example of a trabeated system is in Volubilis.
  Fact 0.1: The Volubilis trabeated example is from the Roman era.
  Fact 0.2: In Volubilis, one side of the Decumanus Maximus is lined with trabeated elements.
  Fact 0.3: In Volubilis, the opposite side of the roadway is designed in arched style.

Retrieved items:
<item 1>
Romanesque art
If the Virgin Mary was the dedicatee of the church , she might replace Christ here . On the apse walls below would be saints and apostles , perhaps including
narrative scenes , for example of the saint to whom the church was dedicated . On the sanctuary arch were figures of apostles , prophets or the twenty - four ``
elders of the Apocalypse '' , looking in towards a bust of Christ , or his symbol the Lamb , at the top of the arch . The north wall of the nave would contain
narrative scenes from the Old Testament , and the south wall from the New Testament . On the rear west wall would be a Last Judgement , with an enthroned and
judging Christ at the top . The painted crypt of San Isidoro at León , Spain One of the most intact schemes to exist is that at Saint - Savin - sur - Gartempe
in France .
</item 1>

<item 2>
Stone Age
Kiva Standing stones megalith row Stonehenge Pyramid Dwellings Neolithic architecture British megalith architecture Nordic megalith architecture Burdei Cave
Cliff dwelling Dugout Hut Quiggly hole Jacal Longhouse Mud brick Mehrgarh Neolithic long house Pit - house Pueblitos Pueblo Rock shelter Blombos Cave Abri de la
Madeleine Sibudu Cave Stone roof Roundhouse Stilt house Alp pile dwellings Wattle and daub Water management Check dam Cistern Flush toilet Reservoir Water well
Other architecture Archaeological features Broch Burnt mound fulacht fiadh Causewayed enclosure Tor enclosure Circular enclosure Goseck Cursus Henge
Thornborough Oldest buildings Megalithic architectural elements Midden Timber circle Timber trackway Sweet Track Arts and culture Material goods Baskets
Beadwork Beds Chalcolithic Clothing / textiles timeline Cosmetics Glue Hides shoes Ötzi Jewelry amber use Mirrors Pottery Cardium Grooved ware Linear Jōmon
Unstan ware Sewing needle Weaving Wine Winery wine press Prehist Art Art of the Upper Paleolithic Art of the Middle Paleolithic Blombos Cave List of Stone Age
art Bird stone Bradshaw rock paintings Cairn
</item 2>

<item 3>
Atwood machine
( m_ ( 1 ) + m_ ( 2 ) + ( ( I ) \ over ( r ^ ( 2 ) ) ) ) ) ) Practical implementations ( edit ) Atwood 's original illustrations show the main pulley 's axle
resting on the rims of another four wheels , to minimize friction forces from the bearings . Many historical implementations of the machine follow this design .
An elevator with a counterbalance approximates an ideal Atwood machine and thereby relieves the driving motor from the load of holding the elevator cab -- it
has to overcome only weight difference and inertia of the two masses . The same principle is used for funicular railways with two connected railway cars on
inclined tracks , and for the elevators on the Eiffel Tower which counterbalance each other . Ski lifts are another example , where the gondolas move on a
closed ( continuous ) pulley system up and down the mountain . The ski lift is similar to the counter-weighted elevator , but with a constraining force provided
by the cable in the vertical dimension thereby achieving work in both the horizontal and vertical dimensions . Boat lifts are another type of counter-weighted
elevator system approximating an Atwood machine .
</item 3>

<item 4>
Florence Cathedral
The rails were connected end - to - end with lead - glazed iron splices . The cross ties and rails were notched together and then covered with the bricks and
mortar of the inner dome . The cross ties of the bottom chain can be seen protruding from the drum at the base of the dome . The others are hidden . Each stone
chain was supposed to be reinforced with a standard iron chain made of interlocking links , but a magnetic survey conducted in the 1970s failed to detect any
evidence of iron chains , which if they exist are deeply embedded in the thick masonry walls . Brunelleschi also included vertical `` ribs '' set on the corners
of the octagon , curving towards the center point . The Ribs , 13 feet ( 4 meters ) deep , are supported by 16 concealed ribs radiating from center . The ribs
had slits to take beams that supported platforms , thus allowing the work to progress upward without the need for scaffolding . A circular masonry dome can be
built without supports , called centering , because each course of bricks is a horizontal arch that resists compression .
</item 4>

<item 5>
Romanesque art
The Gloucester candlestick , early 12th century The bronze Gloucester candlestick and the brass font of 1108 -- 17 now in Liège are superb examples , very
different in style , of metal casting . The former is highly intricate and energetic , drawing on manuscript painting , while the font shows the Mosan style at
its most classical and majestic . The bronze doors , a triumphal column and other fittings at Hildesheim Cathedral , the Gniezno Doors , and the doors of the
Basilica di San Zeno in Verona are other substantial survivals . The aquamanile , a container for water to wash with , appears to have been introduced to Europe
in the 11th century . Artisans often gave the pieces fantastic zoomorphic forms ; surviving examples are mostly in brass . Many wax impressions from impressive
seals survive on charters and documents , although Romanesque coins are generally not of great aesthetic interest . The Cloisters Cross is an unusually large
ivory crucifix , with complex carving including many figures of prophets and others , which has been attributed to one of the relatively few artists whose name
is known , Master Hugo , who also illuminated manuscripts .
</item 5>

<item 6>
Macedonia (ancient kingdom)
Left , fragments of ancient Macedonian painted roof tiles ( raking , simas , pan-tiles ) , Archaeological Museum of Pella , Greece . Right , the Ionic capital
of a pilaster from the palace at Pella , Archaeological Museum of Pella . Macedonian architecture , although utilizing a mixture of different forms and styles
from the rest of Greece , did not represent a unique or diverging style from other ancient Greek architecture . Among the classical orders , Macedonian
architects favored the Ionic order , especially in the peristyle courtyards of private homes . There are several surviving examples , albeit in ruins , of
Macedonian palatial architecture , including a palace at the site of the capital Pella , the summer residence of Vergina near the old capital Aigeiai , and the
royal residence at Demetrias near modern Volos .
</item 6>

<item 7>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 7>

<item 8>
Post and lintel
See also ( edit ) Wikimedia Commons has media related to Post and Beam and Lintels . Architrave - structural lintel or beam resting on columns - pillars
Atalburu - Basque decorative lintel Dolmen - Neolithic megalithic tombs with structural stone lintels Dougong - traditional Chinese structural element I - beam
- steel lintels and beams Marriage stone - decorative lintel Timber framing - post and beam systems Structural design Opus caementicium Notes ( edit ) Jump up ^
Post and lintel is the main structural system in Northern China , the southern traditional timber buildings which use a column - and - tie structural system .
`` Structural Mechanism Of Southern Chinese Traditional Timber Frame Buildings '' SCIENCE CHINA Technological Sciences. 2011 , Vol 54 ( 7 )
http://www.redorbit.com/news/science/1112427956/structural-mechanism-of-southern-chinese-traditional-timber-frame-buildings/ Jump up ^ Summerson , 13 - 14 Jump
up ^ Summerson , 19 - 21 Jump up ^ C. Michael Hogan , Volubilis , Megalithic Portal , ed .
</item 8>

<item 9>
Romanesque art
In South - Western France , many have survived , with impressive examples at Saint - Pierre , Moissac , Souillac , and La Madeleine , Vézelay -- all daughter
houses of Cluny , with extensive other sculpture remaining in cloisters and other buildings . Nearby , Autun Cathedral has a Last Judgement of great rarity in
that it has uniquely been signed by its creator , Giselbertus . A feature of the figures in manuscript illumination is that they often occupy confined spaces
and are contorted to fit . The custom of artists to make the figure fit the available space lent itself to a facility in designing figures to ornament door
posts and lintels and other such architectural surfaces . The robes of painted figures were commonly treated in a flat and decorative style that bore little
resemblance to the weight and fall of actual cloth . This feature was also adapted for sculpture . Among the many examples that exist , one of the finest is the
figure of the Prophet Jeremiah from the pillar of the portal of the Abbey of Saint - Pierre , Moissac , France , from about 1130 .
</item 9>

<item 10>
Romanesque art
Of all the many examples that occur on Romanesque portals , one of the most outstanding is that of the central figure of Christ at La Madeleine , Vezelay .
Another influence from Insular art are engaged and entwined animals , often used to superb effect in capitals ( as at Silos ) and sometimes on a column itself (
as at Moissac ) . Much of the treatment of paired , confronted and entwined animals in Romanesque decoration has similar Insular origins , as do animals whose
bodies tail into purely decorative shapes . ( Despite the adoption of Hiberno - Saxon traditions into Romanesque styles in England and on the continent , the
influence was primarily one - way . Irish art during this period remained isolated , developing a unique amalgam of native Irish and Viking styles which would
be slowly extinguished and replaced by mainstream Romanesque style in the early 13th century following the Anglo - Norman invasion of Ireland . ) Judas Iscariot
hangs himself , assisted by devils , always a favourite subject of carvers . Autun Cathedral Subject matter ( edit ) Most Romanesque sculpture is pictorial and
biblical in subject .
</item 10>

<item 11>
Romanesque art
A great variety of themes are found on capitals and include scenes of Creation and the Fall of Man , episodes from the life of Christ and those Old Testament
scenes which prefigure his Death and Resurrection , such as Jonah and the Whale and Daniel in the lions ' den . Many Nativity scenes occur , the theme of the
Three Kings being particularly popular . The cloisters of Santo Domingo de Silos Abbey in Northern Spain , and Moissac are fine examples surviving complete , as
are the relief sculptures on the many Tournai fonts found in churches in southern England , France and Belgium . A feature of some Romanesque churches is the
extensive sculptural scheme which covers the area surrounding the portal or , in some case , much of the facade . Angouleme Cathedral in France has a highly
elaborate scheme of sculpture set within the broad niches created by the arcading of the facade . In the Spanish region of Catalonia , an elaborate pictorial
scheme in low relief surrounds the door of the church of Santa Maria at Ripoll .
</item 11>

<item 12>
Florence Cathedral
The spreading problem was solved by a set of four internal horizontal stone and iron chains , serving as barrel hoops , embedded within the inner dome : one at
the top , one at the bottom , with the remaining two evenly spaced between them . A fifth chain , made of wood , was placed between the first and second of the
stone chains . Since the dome was octagonal rather than round , a simple chain , squeezing the dome like a barrel hoop , would have put all its pressure on the
eight corners of the dome . The chains needed to be rigid octagons , stiff enough to hold their shape , so as not to deform the dome as they held it together .
The Duomo viewed from the heights of Piazzale Michelangelo Each of Brunelleschi 's stone chains was built like an octagonal railroad track with parallel rails
and cross ties , all made of sandstone beams 43 centimetres ( 17 in ) in diameter and no more than 2.3 metres ( 7.5 ft ) long . The rails were connected end -
to - end with lead - glazed iron splices .
</item 12>

<item 13>
Post and lintel
Post and lintel - wikipedia Post and lintel Jump to : navigation , search Post and lintel construction of the World Heritage Monument site Airavatesvara Temple
, India Leinster House in Dublin retains columns under a pediment for aesthetic reasons ; the similar façade at the White House at least holds up a porch Timber
frame of a modern building under construction , also using trusses Stonehenge , an example of Neolithic architecture post and lintel construction . In
architecture , post and lintel ( also called prop and lintel or a trabeated system ) is a building system where strong horizontal elements are held up by strong
vertical elements with large spaces between them . This is usually used to hold up a roof , creating a largely open space beneath , for whatever use the
building is designed for . The horizontal elements are called by a variety of names including lintel , header , architrave or beam , and the supporting vertical
elements may be called columns , pillars , or posts . The use of wider elements at the top of the post , called capitals , to help spread the load , is common
to many traditions .
</item 13>

<item 14>
Stone Age
Due to the increased need to harvest and process plants , ground stone and polished stone artifacts became much more widespread , including tools for grinding ,
cutting , and chopping . Skara Brae located on Orkney island off Scotland is one of Europe 's best examples of a Neolithic village . The community contains
stone beds , shelves and even an indoor toilet linked to a stream . The first large - scale constructions were built , including settlement towers and walls ,
e.g. , Jericho and ceremonial sites , e.g. : Stonehenge . The Ġgantija temples of Gozo in the Maltese archipelago are the oldest surviving free standing
structures in the world , erected c. 3600 -- 2500 BCE . The earliest evidence for established trade exists in the Neolithic with newly settled people importing
exotic goods over distances of many hundreds of miles . These facts show that there were sufficient resources and co-operation to enable large groups to work on
these projects . To what extent this was a basis for the development of elites and social hierarchies is a matter of ongoing debate .
</item 14>

<item 15>
Post and lintel
Engineering ( edit ) Post and lintel construction is one of four ancient structural methods of building , the others being the corbel , arch - and - vault , and
truss . There are two main force vectors acting upon the post and lintel system : weight carrying compression at the joint between lintel and post , and tension
induced by deformation of self - weight and the load above between the posts . The two posts are under compression from the weight of the lintel ( or beam )
above . The lintel will deform by sagging in the middle because the underside is under tension and the topside is under compression . See also ( edit )
Wikimedia Commons has media related to Post and Beam and Lintels .
</item 15>

<item 16>
Post and lintel
A. Burnham ( 2007 ) Jump up ^ L. Sprague De Camp , Ancient Engineers : Technology & Invention from the Earliest Times to the Renaissance ( U.S.A. : Barnes and
Noble , 1993 edition ) , 35 . References ( edit ) Summerson , John , The Classical Language of Architecture , 1980 edition , Thames and Hudson World of Art
series , ISBN 0500201773 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Post_and_lintel&oldid=787548858 '' Categories : Architectural elements
Ancient Roman architectural elements Building Construction terminology Doors Windows Timber framing Structural system Talk Contents About Wikipedia فارسی
Gaeilge Edit links This page was last edited on 26 June 2017 , at 00 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ;
additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia
Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
Bed
A mortise or slot is cut vertically in the bedpost . Pins are inserted horizontally in the bed post so that the pins perpendicularly intersect the mortise . For
example , if one looked in the mortise , one might see part of one horizontal pin at the bottom of the mortise and a part of a second pin toward the top of the
mortise . Hooks are installed at the end of the rail . Usually these hooks are part of a plate that is attached to the rail . The hooks then are inserted into
the bed post mortise and hook over the pins . Plate - and - hook fastener . Instead of pins inserted horizontally into the bedpost , an eye plate ( post plate )
is installed on the bedpost . The hooks are installed on the rail , either as surface mount or recessed . Depending on the hardware , the bedpost may require a
mortise in order to allow the hooks to fasten to the plate . This is also referred to as a keyhole fastener , especially if the connector is more of a `` plug
'' than a `` hook '' . Bed bolts ( `` through - bolts '' ) are a different means of a knock - down connection .
</item 17>

<item 18>
Post and lintel
As with the Roman temple portico front and its descendents in later classical architecture , trabeated features were often retained in parts of buildings as an
aesthetic choice . The classical orders of Greek origin were in particular retained in buildings designed to impress , even though they usually had little or no
structural role . Contents ( hide ) 1 Lintel beams 2 Engineering 3 See also 4 Notes 5 References Lintel beams ( edit ) Further information : Beam ( structure )
In architecture , a post-and - lintel or trabeated system refers to the use of horizontal beams or lintels which are borne up by columns or posts . The name is
from the Latin trabs , beam ; influenced by trabeatus , clothed in the trabea , a ritual garment . A noteworthy example of a trabeated system is in Volubilis ,
from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched
style . In India the style was used originally for wooden construction , but later the technique was adopted for stone structures for decorated load - bearing
and purely ornamented non-structural purposes .
</item 18>

<item 19>
Florence Cathedral
A modern understanding of physical laws and the mathematical tools for calculating stresses were centuries in the future . Brunelleschi , like all cathedral
builders , had to rely on intuition and whatever he could learn from the large scale models he built . To lift 37,000 tons of material , including over 4
million bricks , he invented hoisting machines and lewissons for hoisting large stones . These specially designed machines and his structural innovations were
Brunelleschi 's chief contribution to architecture . Although he was executing an aesthetic plan made half a century earlier , it is his name , rather than Neri
's , that is commonly associated with the dome . Brunelleschi 's ability to crown the dome with a lantern was questioned and he had to undergo another
competition , even though there had been evidence that Brunelleschi had been working on a design for a lantern for the upper part of the dome . The evidence is
shown in the curvature , which was made steeper than the original model . He was declared the winner over his competitors Lorenzo Ghiberti and Antonio Ciaccheri
.
</item 19>

<item 20>
Post and lintel
The trabeated system is a fundamental principle of Neolithic architecture , Ancient Indian architecture , Ancient Greek architecture and Ancient Egyptian
architecture . Other trabeated styles are the Persian , Lycian , Japanese , traditional Chinese , and ancient Chinese architecture , especially in northern
China , and nearly all the Indian styles . The traditions are represented in North and Central America by Mayan architecture , and in South America by Inca
architecture . In all or most of these traditions , certainly in Greece and India , the earliest versions developed using wood , which were later translated
into stone for larger and grander buildings . Timber framing , also using trusses , remains common for smaller buildings such as houses to the modern day . The
biggest disadvantage to a post and lintel construction is the limited weight that can be held up , and the small distances required between the posts . Ancient
Roman architecture 's development of the arch allowed for much larger structures to be constructed . The arcuated system spreads larger loads more effectively ,
and replaced the post and lintel trabeated system in most larger buildings and structures , until the introduction of steel girder beams in the industrial era .
</item 20>
=== END ITEM id=401b1250f99b9d11 ===

=== ITEM id=72e6bbfe64b3f048 ===
Gold sentences and facts:
Sentence 0:  There is no optimal strategy involved as play entirely rests upon a random drawing of the cards.
  Fact 0.0: There is no optimal strategy involved in the game.
  Fact 0.1: Play in the game entirely rests upon a random drawing of the cards.
Sentence 1: Diplomacy is a strategic board game created by Allan B. Calhamer in 1954 and released commercially in 1959.
  Fact 1.0: Diplomacy is a strategic board game.
  Fact 1.1: Diplomacy was created by Allan B. Calhamer.
  Fact 1.2: Diplomacy was created in 1954.
  Fact 1.3: Diplomacy was released commercially in 1959.
Sentence 2:  Its main distinctions from most board wargames are its negotiation phases (players spend much of their time forming and betraying alliances with other players and forming beneficial strategies) and the absence of dice and other game elements that produce random effects.
  Fact 2.0: Diplomacy's main distinctions from most board wargames include its negotiation phases.
  Fact 2.1: In Diplomacy's negotiation phases, players spend much of their time forming and betraying alliances with other players.
  Fact 2.2: In Diplomacy's negotiation phases, players spend much of their time forming beneficial strategies.
  Fact 2.3: Diplomacy's main distinctions from most board wargames include the absence of dice and other game elements that produce random effects.

Retrieved items:
<item 1>
Uncle Wiggily
Uncle Wiggily Longears is the main character of a series of children's stories by American author Howard R. Garis.

 He began writing the stories for the "Newark News" in 1910.

 Garis penned an Uncle Wiggily story every day (except Sundays) for more than 30 years, and published 79 books within the author's lifetime.

 According to his obituary in the "Chicago Tribune", a walk in the woods in Verona, New Jersey was his inspiration.

 The books featured work by several illustrators, notably Lansing Campbell.

 Other illustrators of the series included George L. Carlson, Louis Wisa, Elmer Rache, Edward Bloomfield, Lang Campbell and Mary and Wallace Stover.
</item 1>

<item 2>
Can't Stop (board game)
Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.

 It was reprinted by Face 2 Face Games in 2007.

 An iOS version was developed by Playdek and released in 2012.

 The goal of the game is to "claim" (get to the top of) three of the columns before any of the other players can.

 But the more that the player risks rolling the dice during a turn, the greater the risk of losing the advances made during that turn.
</item 2>

<item 3>
Sher-bakar
Sher-bakar is a two-player abstract strategy board game from Punjab, India.

 It is a hunt game.

 It uses an Alquerque board, and therefore, Sher-bakar is specifically a tiger hunt game (or tiger game).

 There are two tigers attempting to elude and capture as many of the other player's pieces which in other hunt games in this part of the world is often referred
to as a goat, cows, lamb, or men.

 An interesting and uncommon feature in this game is that the goats, cows, lamb, or men are piled up on four points of the board at the beginning of the game.

 Piling up pieces is an unusual feature in hunt games or any board game in general.

 The only other hunt game that uses this feature is Bagh bandi, a game closely related to Sher-bakar.

 Hereinforth, the white pieces will be referred to as goats.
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
Pukwudgie
A Pukwudgie also spelled Puk-Wudjie (another spelling, "Puck-wudj-ininee", is translated by Henry Schoolcraft as "little wild man of the woods that vanishes")
is a creature found in Delaware and Wampanoag folklore, sometimes said to be 2 to .
</item 5>

<item 6>
Kolejka (game)
Kolejka ( ; Polish for "queue" or "line (of people)") is a board game designed by Karol Madaj and launched in February 2011 by Poland's Institute of National
Remembrance.

 It was designed to teach young generations about the hardships under communism (1945–1989), particularly the difficulty of acquiring consumer goods in the
shortage economy.

 The game has been described as inspired by "Monopoly".
</item 6>

<item 7>
TriBond
TriBond is a board game that has sold over 3 million copies in 14 countries since its release in 1990.

 It requires players to determine a common bond between three subjects.

 It follows in the tradition of "Trivial Pursuit", "Outburst" and other adult boardgames that require a wide range of knowledge but "TriBond" requires some
problem solving ability as well.
</item 7>

<item 8>
Icehouse pyramids are stackable game pieces invented by Andrew Looney and John Cooper in 1987; Treehouse uses a die to guide moves matching players’
configurations to a shared one. Awithlaknannai Mosona is a Zuni Alquerque-related capture game documented in 1907. Alhambra (2003) is Dirk Henn’s Arabian-themed
tile game. Brunei’s Pasang scores captured tokens; Punjab’s Sher-bakar is a tiger hunt
</item 8>

<item 9>
Uncle Wiggily (board game)
Uncle Wiggily Game is a track board game based on a character in a series of children's books by American writer Howard Roger Garis.

 The game is of the "racing" variety in the style of the European "Goose Game".

 Players advance along the track from Uncle Wiggily's Bungalow to Dr. Possum's House.

 There is no optimal strategy involved as play entirely rests upon a random drawing of the cards.

 The game was first published by Milton Bradley in 1916 and has seen several editions with minor modifications over the years.

 "Uncle Wiggily" remains one of the first and favorite games of childhood, and, with "Candy Land", is considered a classic juvenile American board game.
</item 9>

<item 10>
Dungeons &amp; Dragons Basic Game
The Dungeons & Dragons Basic Game is an introductory version of "Dungeons & Dragons" ("D&D") role-playing game packaged in the form of a board game.

 The original game was released in 2004 by Wizards of the Coast and was designed by Jonathan Tweet, one of the "D&D" 3rd edition designers.

 A new version of this game was released in September 2006.
</item 10>

<item 11>
Alhambra (board game)
Alhambra (German: Der Palast von Alhambra , literally "The Palace of the Alhambra") is a 2003 tile-based German-style board game designed by Dirk Henn.

 It was originally published in Germany by Queen Games in a language-interdependent version; an English-specific version was released in North America by the
now-defunct Überplay.

 The game is an Arabian-themed update, set during the construction of the Alhambra palace in 14th century Granada, of the 1998 stock trading board game "Stimmt
So!"

, which in turn was an update of the 1992 mafia influence board game "Al Capone"; the original version was subsequently released as "".
</item 11>

<item 12>
Uncle Wiggily in Connecticut
"Uncle Wiggily in Connecticut" is a short story by J. D. Salinger, which appears in his collection "Nine Stories".

 It was originally published in the March 20, 1948 issue of "The New Yorker".
</item 12>

<item 13>
The entries cover games across several eras and genres: Japan-only 1989 Famicom game *A Week of Garfield*, based on the comic; *Kill Doctor Lucky*, a humorous
1996 board game that won a 1997 Origins Award; Sid Sackson’s dice-risk racing game *Can’t Stop* (1980; reprinted 2007, iOS 2012); 2003 light war game *Attack!*,
also an Origins Award winner; the luck-based
</item 13>

<item 14>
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
</item 14>

<item 15>
Diplomacy (game)
Diplomacy is a strategic board game created by Allan B. Calhamer in 1954 and released commercially in 1959.

 Its main distinctions from most board wargames are its negotiation phases (players spend much of their time forming and betraying alliances with other players
and forming beneficial strategies) and the absence of dice and other game elements that produce random effects.

 Set in Europe before the beginning of World War I, "Diplomacy" is played by two to seven players, each controlling the armed forces of a major European power
(or, with fewer players, multiple powers).

 Each player aims to move his or her few starting units and defeat those of others to win possession of a majority of strategic cities and provinces marked as
"supply centers" on the map; these supply centers allow players who control them to produce more units.
</item 15>

<item 16>
Homeworld (Relic/Sierra, 1999) is a 3D space RTS about Kushan survivors reclaiming Hiigara; fleets persist across missions. Board-game designer Francis Tresham
founded Hartland Trefoil, created Civilization and 1829, and influenced Sid Meier games. Plaid Hat Games, founded by Colby Dauch in 2009, launched Summoner
Wars. Big Fish’s Mystery Case Files: Dire Grove (sixth entry) and Escape from
</item 16>

<item 17>
TriBond (1990) is a knowledge-and-reasoning board game sold in 14 countries. Tapp-Tarock, an Austrian three-player tarot game recorded in 1821, was once popular
in Viennese cafés. Three-card brag, a 16th-century British bluffing game descended from Primero, helped inspire poker. Triomphe, a late-15th-century
trick-taking game, introduced randomly chosen trumps and inspired many later games. Ombre
</item 17>

<item 18>
Kill Doctor Lucky
Kill Doctor Lucky is a humorous board game designed by James Ernest and released in 1996 by Cheapass Games.

 In 1998, "Kill Doctor Lucky" won the Origins Award for "Best Abstract Board Game of 1997".
</item 18>

<item 19>
Ghettopoly
Ghettopoly is a parody of "Monopoly" released in 2003.

 Invented by David Chang, it uses "Monopoly"-like mechanics in the atmosphere of a caricaturized United States ghetto.
</item 19>

<item 20>
Treehouse (game)
Treehouse is a game in which players try to get their configuration of Icehouse pieces to match the central configuration, shared by all players.

 The rolling of the special "Treehouse Die" tells the player what kind of move to make to change his own or the central configuration, and then he does so to
best move towards the goal.
</item 20>
=== END ITEM id=72e6bbfe64b3f048 ===

=== ITEM id=674fd3b01eafa9b3 ===
Gold sentences and facts:
Sentence 0: The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
  Fact 0.0: The Consul is an opera.
  Fact 0.1: The Consul is an opera in three acts.
  Fact 0.2: The Consul has music by Gian Carlo Menotti.
  Fact 0.3: The Consul has a libretto by Gian Carlo Menotti.
  Fact 0.4: The Consul is Gian Carlo Menotti's first full-length opera.
Sentence 1:  He completed the music for the opera while living in Zurich in 1916.
  Fact 1.0: Gian Carlo Menotti completed the music for The Consul.
  Fact 1.1: Gian Carlo Menotti completed the music for The Consul in 1916.
  Fact 1.2: Gian Carlo Menotti was living in Zurich in 1916.
  Fact 1.3: Gian Carlo Menotti completed the music for The Consul while living in Zurich.

Retrieved items:
<item 1>
The entries span opera, music, theatre, literature and Renaissance history. Bernhard Bötel sang roles from Mozart to Verdi; operas range from Gluck and Hasse to
Rossini and later composers. Commedia dell’arte’s masked stock characters, improvisation and lazzi are described. Musical highlights include Tchaikovsky’s
Second Piano Concerto, Debussy’s *Masques* and Bartók’s quartets. Other topics include Verdi’s Busseto theatre,
</item 1>

<item 2>
Consul fabius
Consul fabius, the tiger leafwing, is the most common and well known species of the genus "Consul" of subfamily Charaxinae in the brush-footed butterfly family
(Nymphalidae).

 It is found all over the Neotropics.
</item 2>

<item 3>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 3>

<item 4>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 4>

<item 5>
Arlecchino (opera)
Arlecchino, "oder Die Fenster" ("Harlequin, or The Windows", is a one-act opera with spoken dialog by Ferruccio Busoni, with a libretto in German, composed in
1913.

 He completed the music for the opera while living in Zurich in 1916.

 It is a number opera written in neo-classical style and includes ironic allusions to operatic conventions and situations typical of the late 18th and early
19th centuries.

 It even includes a parody of a duel.
</item 5>

<item 6>
Harlequin
Harlequin ( ; Italian: "Arlecchino" ] , French: "Arlequin" ] , Old French "Harlequin") is the best-known of the "zanni" or comic servant characters from the
Italian "Commedia dell'arte".

 The role is traditionally believed to have been introduced by Zan Ganassa in the late 16th century, and was definitively popularized by the Italian actor
Tristano Martinelli in Paris in 1584–1585 and became a stock character after Martinelli's death in 1630.
</item 6>

<item 7>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 7>

<item 8>
Cantarella
Cantarella was a poison allegedly used by the Borgias during the papacy of Pope Alexander VI.

 It was probably a variation of arsenic or cantharidin powder (made from blister beetles) .

 The use of this poison is not well documented in any of the papal records and it was most likely conceived after 1503 as part of Pope Julius II's effort to
remove his name from the records.
</item 8>

<item 9>
La Surprise de l'amour
Like many of Marivaux's , "La Surprise de l'amour" makes use of stock characters from the Commedia dell'arte.

 In this play, Arlequin and Columbine are featured.
</item 9>

<item 10>
Pedrolino
Pedrolino is a "primo zanni", or comic servant, of the "Commedia dell'Arte"; the name is a hypocorism of "Pedro" (Peter), via the suffix "-lino".

 The character made its first appearance in the last quarter of the 16th century, apparently as the invention of the actor with whom the role was to be long
identified, Giovanni Pellesini.

 Contemporary illustrations suggest that his white blouse and trousers constituted "a variant of the typical "zanni" suit", and his Bergamasque dialect marked
him as a member of the "low" rustic class.

 But if his costume and social station were without distinction, his dramatic role was certainly not: as a multifaceted "first" "zanni", his character was—and
still is—rich in comic incongruities.
</item 10>

<item 11>
Gilles (stock character)
Gilles (] )—sometimes Gille—is a stock character of French farce and Commedia dell'Arte.

 He enjoyed his greatest vogue in 18th-century France, in entertainments both at the fairgrounds of the capital and in private and public theaters, though his
origins can be traced back to the 17th century and, possibly, the century previous.

 A "zanni", or comic servant, he is a type of bungling clown, stupid, credulous, and lewd—a character that shares little, problematically, with the sensitive
figure in Watteau's famous portrait that, until the latter half of the 20th century, bore his name alone.

 Gilles fades from view in the 19th century, to persist in the 20th and 21st as the Belgian Gilles of Binche Carnival.
</item 11>

<item 12>
Columbina
Columbina (in Italian Colombina, meaning "little dove"; in French and English Colombine) is a stock character in the "Commedia dell'Arte".

 She is Harlequin's mistress, a comic servant playing the tricky slave type, and wife of Pierrot.

 Rudlin and Crick use the Italian spelling Colombina in "Commedia dell'arte: A Handbook for Troupes".
</item 12>

<item 13>
Commedia dell'arte
Commedia dell'arte (] , comedy of the profession) was an early form of professional theatre, originating from Italy, that was popular in Europe from the 16th
through the 18th century.

 "Commedia dell'arte" also is known as "commedia alla maschera", "commedia improvviso", and "commedia dell'arte all'improvviso".

 "Commedia" is a form of theatre characterized by masked "types" which began in Italy in the 16th century and was responsible for the advent of actresses
(Isabella Andreini) and improvised performances based on sketches or scenarios.

 A "commedia", such as "The Tooth Puller", is both scripted and improvised.

 Characters' entrances and exits are scripted.

 A special characteristic of "commedia dell'arte" are the "lazzi".

 A "lazzo" is a joke or "something foolish" or "witty".

 Another characteristic of "commedia dell'arte" is pantomime, which is mostly used by the character Arlecchino (Harlequin).
</item 13>

<item 14>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 14>

<item 15>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 15>

<item 16>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 16>

<item 17>
Niccolò Barbieri
Niccolò (or Nicolò) Barbieri (Vercelli, 1586 - 1641) was an Italian writer and actor of the commedia dell'arte theatrical genre.

 He was also known as Beltrame di Milano ("Beltrame of Milan") in reference to one of his most popular characters, Beltrame; this was the main character of one
of Barbieri's best known plays, "L'inavertito", which is known to have inspired Moliere's "L'Étourdi ou Les Contretemps" ("The Blunderer").

 Besides popularizing Beltrame, Barbieri is also credited with creating another "commedia dell'arte" mask, Scapino.
</item 17>

<item 18>
Pierrot lunaire (book)
Pierrot lunaire: rondels bergamasques ("Moonstruck Pierrot: bergamask rondels") is a collection of fifty poems published in 1884 by the Belgian poet Albert
Giraud (born Emile Albert Kayenburgh), who is usually associated with the Symbolist Movement.

 The protagonist of the cycle is Pierrot, the comic servant of the French Commedia dell'Arte and, later, of Parisian boulevard pantomime.

 The early 19th-century Romantics, Théophile Gautier most notably, had been drawn to the figure by his Chaplinesque pluckiness and pathos, and by the end of the
century, especially in the hands of the Symbolists and Decadents, Pierrot had evolved into an alter-ego of the artist, particularly of the so-called poète
maudit.

 He became the subject of numerous compositions, theatrical, literary, musical, and graphic.
</item 18>

<item 19>
Tartaglia (commedia dell'arte)
Tartaglia is a dainty character in the Commedia dell'arte.

 He is farsighted and with a minor stutter (hence his name; cf. Spanish tartamudear), he is usually classed as one of the group of old characters (vecchio) who
appears in many scenarios as one of the lovers (innamorati).

 His social status varies; he is sometimes a bailiff, lawyer, notary or chemist.

 Dramatist Carlo Gozzi turned him into a statesman, and so he remained thereafter.

 Tartaglia wears a large felt hat, an enormous cloak, oversized boots, a long sword, a giant moustache and a cardboard nose.

 He usually represents the lower working class but at times the middle or upper class in the commedia dell'arte.

 In the opera "Le maschere" by Mascagni, one of the characters is Tartaglia, a stuttering servant.
</item 19>

<item 20>
Commedia dell’arte, Italy’s 16th–18th-century professional masked theatre, combined scripted scenarios, improvisation, pantomime and comic lazzi. Stock figures
included Harlequin, Columbina, Pierrot, Pedrolino, Tartaglia and French clown-servant Gilles. Niccolò Barbieri (1586–1641), actor-writer known as Beltrame,
created Scapino; his play *L’inavertito* inspired M
</item 20>
=== END ITEM id=674fd3b01eafa9b3 ===
