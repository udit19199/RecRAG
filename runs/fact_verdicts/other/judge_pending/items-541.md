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

=== ITEM id=005c8e48eeb85638 ===
Gold sentences and facts:
Sentence 0: The previous department issued firearm for CHP officers is the Smith & Wesson Model 4006 TSW in . 40 S&W . As of August 2017 , the department has begun replacing the 4006 TSW with the Smith & Wesson M&P in . 40 S&W . Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12 ‐ gauge shotgun and a Sig Sauer M400 rifle in 5.56 mm . Less Lethal options for officers include OC Pepper Spray and the PR - 24 Side Handle Baton . The ASP Expandable Straight Baton is authorized as an optional piece of equipment for officers completing their probationary year . Additionally , officers are authorized to carry the TASER X2 Defender . In early 2009 , officers have been allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols .
  Fact 0.0: The previous department-issued firearm for CHP officers is the Smith & Wesson Model 4006 TSW in .40 S&W.
  Fact 0.1: As of August 2017, the CHP department has begun replacing the Smith & Wesson 4006 TSW with the Smith & Wesson M&P in .40 S&W.
  Fact 0.2: Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12-gauge shotgun.
  Fact 0.3: Each CHP patrol vehicle is equipped with a Sig Sauer M400 rifle in 5.56 mm.
  Fact 0.4: Less lethal options for CHP officers include OC Pepper Spray.
  Fact 0.5: Less lethal options for CHP officers include the PR-24 Side Handle Baton.
  Fact 0.6: The ASP Expandable Straight Baton is authorized as an optional piece of equipment for CHP officers completing their probationary year.
  Fact 0.7: CHP officers are authorized to carry the TASER X2 Defender.
  Fact 0.8: In early 2009, CHP officers were allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols.

Retrieved items:
<item 1>
California Highway Patrol
The Ford Crown Victoria Police Interceptor averaged 16 mpg city and 24 mpg highway . The new Ford Police Interceptor Utility Vehicle costs $26,578 , which
includes a 5 - year , 100,000 - mile warranty . The Department was paying $24,043 for the Ford Crown Victoria Police Interceptors and recently spent hundreds of
thousands of dollars per month to maintain all vehicles no longer covered by warranty . Several vehicles were allocated to public affairs officers and are used
for recruiting purposes . An example of these vehicles can be seen at the California State Fair and other venues . CHP also uses Chevy Silverados , Dodge Rams (
for commercial vehicle enforcement ) , Ford Expedition , and Chevrolet Tahoe for their divisions that snow frequently or have certain terrains to permit off -
road driving . In July 2016 , it was announced that the CHP would be taking delivery of 516 2016 Dodge Chargers . In 2017 , it was announced that the CHP were
going to start using Chevrolet Tahoe Police Patrol Vehicles ( PPV ) for rural and resident posts .
</item 1>

<item 2>
California Highway Patrol
Additionally , the CHP has dozens of narcotic patrol and explosive detection K ‐ 9 teams stationed throughout the state . One of the California Highway Patrol
's additional responsibilities includes a governor protection detail . Somewhat controversially , the cities of Oakland and Stockton have contracted with the
California Highway Patrol to assist their police departments with local patrol duties , including traffic stops and responding to 911 calls . Pay and pensions (
edit ) Average officer pay was $118,000 in 2014 . By law , salaries are set by an average of the five largest police departments in the state . In 2012 , the
top paid CHP officer received $483,581 , 44 other officers earning over $200,000 , and over 5,000 officers receiving at over $100,000 . In 2011 , CHP officers
earned $82.4 million in overtime , triple the amount in the second largest state , and with one officer earning over $93,000 in overtime alone . Officers are
strictly prohibited from working more than 16.5 hours at a time before having to take a minimum 8 hour break .
</item 2>

<item 3>
California Highway Patrol
Beginning in 2013 , the CHP switched to the Ford Explorer - based Ford Police Interceptor Utility fleet vehicles because the Ford Crown Victoria Police
Interceptor was being phased out of production . CHP officers are responsible for investigating and disposing of car accidents , disabled vehicles , debris ,
and other impediments to the free flow of traffic . They are often the first responders at the scene of an accident ( or obstruction ) , and in turn summon
paramedics , firefighters , tow truck drivers or Caltrans personnel . The CHP files traffic collision reports for state highways and within unincorporated areas
. The CHP responds to and investigates all accidents involving school buses throughout the state including incorporated cities . CHP also has Multidisciplinary
Accident Investigation Teams ( MAIT ) for the investigation of traffic collisions . Special responsibilities ( edit ) The CHP also publishes data on traffic
accidents in California from a database called SWITRS ( Statewide Integrated Traffic Records System ) . Members of the CHP SWAT Team After the September 11 ,
2001 attacks the CHP became responsible for securing and patrolling a number of potential terrorist targets in California .
</item 3>

<item 4>
California Highway Patrol
Weapons ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( September 2014 ) ( Learn how and when to remove this template message ) The previous department issued firearm for
CHP officers is the Smith & Wesson Model 4006 TSW in . 40 S&W . As of August 2017 , the department has begun replacing the 4006 TSW with the Smith & Wesson M&P
in . 40 S&W . Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12 ‐ gauge shotgun and a Sig Sauer M400 rifle in 5.56 mm . Less Lethal
options for officers include OC Pepper Spray and the PR - 24 Side Handle Baton . The ASP Expandable Straight Baton is authorized as an optional piece of
equipment for officers completing their probationary year . Additionally , officers are authorized to carry the TASER X2 Defender . In early 2009 , officers
have been allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols .
</item 4>

<item 5>
California Highway Patrol
Cases.justia.com . Retrieved 2014 - 08 - 19 . Jump up ^ ( 4 ) Jump up ^ https://www.chp.ca.gov/notify-chp/auto-theft Jump up ^ CHP Terms Explained Further
reading ( edit ) Crane , Bob , California Association of Highway Patrolmen Golden Chronicle 1920 -- 1970 , ( Sacramento , California : California Association of
Highway Patrolmen , 1970 ) . External links ( edit ) Official website CHP Traffic Incident Information Page CHP recruitment website California Association of
Highway Patrolmen ( CAHP ) website ( hide ) Highway patrol / state police in the United States See also : Law enforcement in the United States and Highway
patrol States Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii ( does not have a statewide police agency ) Idaho
Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New Hampshire New
Jersey New Mexico New York North Carolina North Dakota Ohio Oklahoma Oregon Pennsylvania Rhode Island South Carolina South Dakota Tennessee Texas Utah Vermont
Virginia Washington West Virginia Wisconsin Wyoming Federal district District of Columbia Insular areas American Samoa Guam Northern Mariana Islands Puerto Rico
U.S.
</item 5>

<item 6>
California Highway Patrol
Legal jurisdiction As per operations jurisdiction Governing body California State Legislature Constituting instrument Senate Bill 869 Headquarters Sacramento ,
California Officers 7,608 ( as of 2016 ) Civilians 3,276 ( as of 2014 ) Commissioner responsible Warren Stanley Parent agency California State Transportation
Agency ( CALSTA ) Facilities Commands 8 Field Divisions 16 Commercial Enforcement Facilities 103 Area Offices Patrol cars Ford Explorer - based Police
Interceptor Utility Vehicle Dodge Charger - Police Ford Crown Victoria - Police Planes Cessna 206 Website http://www.chp.ca.gov http://www.chpcareers.com The
California Highway Patrol ( CHP ) is a law enforcement agency of the state of California . The primary mission of the CHP is to ensure safety and enforce
traffic laws on all California highways and county roads in unincorporated areas . The CHP promotes traffic safety by inspecting commercial vehicles , as well
as inspecting and certifying school buses , ambulances , and other specialized vehicles . The California State Legislature established the California Highway
Patrol as a branch of the Division of Motor Vehicles in the Department of Public Works , with legislation signed by Governor C. C. Young on August 14 , 1929 .
</item 6>

<item 7>
California Highway Patrol
It was established as a separate department by Governor Earl Warren in 1947 . The CHP gradually assumed increased responsibility beyond the enforcement of the
State Vehicle Act and eventually merged with the smaller California State Police in 1995 . It is currently organized as part of the California State
Transportation Agency ( CALSTA ) . In addition to its highway patrol duties , the CHP also provides other services including protecting state buildings and
facilities ( most notably the California State Capitol ) and bodyguarding state officials . The CHP also works with municipal law enforcement agencies ,
providing assistance in investigations , patrol , and other aspects of law enforcement . The California Highway Patrol is the largest state police agency in the
United States , with more than 10,500 employees , 7,608 of whom are sworn officers , according to FBI data and data released by the CHP .
</item 7>

<item 8>
California Highway Patrol
California Highway Patrol - wikipedia California Highway Patrol Jump to : navigation , search This article is about the California Highway Patrol ( CHP ) . For
the California State Police ( CSP ) , see California State Police . California Highway Patrol CHP Patch CHP Door Shield CHP Badge CHP Logo Abbreviation CHP
Motto Safety , Service , and Security Agency overview Formed August 14 , 1929 ; 88 years ago ( 1929 - 08 - 14 ) Employees 10,551 ( as of 2014 ) Annual budget $2
billion ( as of 2014 ) Jurisdictional structure Operations jurisdiction California , ( ( U.S. ) ) Map of California Highway Patrol 's jurisdiction . Size
163,696 square miles ( 423,970 km ) Population 39,536,653 ( 2017 est . )
</item 8>

<item 9>
California Highway Patrol
Local police or the local sheriff 's department having a contract with an incorporated city are primarily responsible for investigating and enforcing traffic
laws in incorporated cities , but the CHP can still enforce traffic laws on any public road anywhere in the state . While the agency 's primary mission is
related to transportation , it also possesses full law enforcement authority and can enforce any state law anywhere in the state . Furthermore , CHP officers
act as bailiffs for the California Supreme Court and California Court of Appeal , as well as security at State of California buildings . The Ford Police
Interceptor Utility Vehicle replaced the Ford Crown Victoria Police Interceptor in 2013 . CHP officers enforce the California Vehicle Code , pursue fugitives
spotted on the highways , and attend to all significant obstructions and crashes within their jurisdiction . They patrol in various vehicles including Ford
Crown Victoria Police Interceptors , Dodge Charger ( LX ) s , Chevrolet Camaros , BMW R1150RT ‐ P motorcycles , Cessna 206 airplanes , and helicopters which
include Bell OH ‐ 58As , Bell 206L ‐ IVs and Eurocopter AS ‐ 350B ‐ 3s .
</item 9>

<item 10>
California Highway Patrol
These trucks carried a sign which said `` Highway Patrol '' . The CHP organizers decided it would be best to contact the AAA to see if they would object to the
state using this name . The AAA considered the idea , and gave their consent . See also ( edit ) California portal Law enforcement / Law enforcement topics
portal Wikimedia Commons has media related to California Highway Patrol . Highway patrol List of law enforcement agencies in California State patrol State
police References ( edit ) ^ Jump up to : ( 1 ) Jump up ^ ( 2 ) ^ Jump up to : https://www.youtube.com/watch?v=-_twhSSk9T0 ^ Jump up to : History of CHP ; the
CHP - CSP Merger Archived 2010 - 05 - 28 at the Wayback Machine . Jump up ^ Multidisciplinary Accident Investigation Teams ( MAIT ) website Jump up ^ News
Release 05 - 42 , Media Relations Office , California Highway Patrol , 29 September 2005 Jump up ^ Richards , Kathleen . `` Are CHP Patrols in Oakland Worth It
? '' . East Bay Express . Retrieved 2014 - 08 - 19 .
</item 10>

<item 11>
California Highway Patrol
Early motorcycles used included Indian , Harley - Davidson and Henderson manufactured bikes during the 1920s and 30s ; though by 1941 the main manufacturers
used at the training academy were Harley - Davidson and Indian . In the 1970s CHP decided to renew their Harleys fleet and tested many motorcycles such as Honda
750 four , Suzuki 850 , Moto Guzzi and finally Kawasaki Z900 and then 1000C1 made famous in CHiPs . In 1998 CHP began using the BMW R1100RT - P , with features
including a helmet interface for communications , two batteries , and a top speed of 130 miles per hour ( 210 km / h ) . Vehicles ( edit ) California Highway
Patrol cruiser on display at Public Safety Day in Lakewood , California . The Department of General Services is responsible for selecting a vehicle based on
price , performance and payload capacity for the CHP . The bid specifications require a pursuit - rated , rear - wheel drive or all - wheel drive that can carry
at least 1,500 pounds , the approximate weight of four officers , their equipment , and the police vehicle equipment .
</item 11>

<item 12>
California Highway Patrol
As of July 2013 , CHP had not purchased patrol vehicles since January 2011 and their fleet was rapidly aging . On average , CHP patrol vehicles are driven
33,000 miles per year . Half of their 2,153 - vehicle fleet had over 100,000 miles as of June 2013 . After 100,000 miles the warranty on CHP vehicles expires ,
forcing CHP to pay for maintenance costs . In July 2013 , the CHP was authorized to purchase up to 751 new vehicles to begin replacing its aging fleet ,
starting with cars that have the highest mileage . Through a public , competitive bidding process , the Ford Police Interceptor Utility Vehicle ( Explorer ) was
selected as the new enforcement vehicle for the CHP in 2013 . The Ford Police Interceptor Utility Vehicle is All Wheel Drive and powered by a V6 , 3.7 Liter
engine . It is a Flex Fuel vehicle that can use gasoline or E85 and gets 16 mpg city and 21 mpg highway . Several Dodge Charger Police Packages were also
purchased for testing . The Ford Crown Victoria Police Interceptor averaged 16 mpg city and 24 mpg highway .
</item 12>

<item 13>
California Highway Patrol
The memorial once stood at the former Newhall office , but was rebuilt at the new site , about one mile ( 1.6 km ) from the scene of the slayings . Mergers (
edit ) On July 12 , 1995 , the California State Police , which was a separate agency , was merged into the CHP , thus greatly expanding the agency 's mandate .
In addition to safety on the state highway system , it is now responsible for the safety of all elected state officials and all people who work in or are
utilizing a state building in California , such as the State Capitol Building in Sacramento . It has also been discussed to merge the Law Enforcement Division
of the California Department of Fish and Wildlife into the California Highway Patrol . By doing so , this may allow for better protection of California 's
environment and natural resources . The underfunded CDFW Law Enforcement Division has faced low numbers of Game Wardens also known as Wildlife Officers for the
last ten years ; a similar idea is already in place in Oregon and Alaska , where the Oregon State Police and Alaska State Troopers serve as game wardens under a
separate fish and wildlife division within the two departments .
</item 13>

<item 14>
California Highway Patrol
This is because of their ability to carry a larger `` basic load '' of normal issue equipment , equipment that may be only in a few cars , and / or not carried
by patrol cars at all , in a more urban setting . Aircraft ( edit ) CHP AS 350 B3 in flight . The CHP utilizes both helicopters and fixed - wing aircraft . In
2017 the fleet consisted of : 15 Airbus Helicopters ( Eurocopter ) AS350B3 Squirrels 11 Cessna T206H Turbo Stationairs 4 Gippsaero GA8 TC - 320 Airvans 2 Hughes
( MD500 ) 369Ds 1 Cessna 182S Skylane 1 Raytheon ( Beechcraft ) B300 Super King Air Rogue officers ( edit ) George Gwaltney ( edit ) A former officer from
Barstow , was convicted on May 10 , 1984 , in federal court , for the on ‐ duty rape and slaying of 23 - year - old Robin Bishop on January 11 , 1982 .
</item 14>

<item 15>
California Highway Patrol
Cold weather and utility uniforms are dark blue . California Highway Patrol campaign hat . Leather gear is black with brass snaps and buckles . Standard traffic
enforcement patrol vehicles are required by state law to have a white door with , in the case of the CHP , a star . The CHP operates traditional black and white
as well as all - white patrol vehicles . The California Highway Patrol is one of the few organizations to continue to use the older toll - free `` Zenith 1 ‐
2000 '' number . With the falling cost of telephone area code 800 and 888 numbers , most organizations have chosen to switch to one of the newer numbers and
discontinue use of the Zenith service , which requires operator assistance . The CHP 's traditions include its own radio codes , widely adopted by local
agencies . The most important is 11 ‐ 99 , which signifies that an officer needs emergency assistance or that an officer is down . In 1981 a charitable
foundation called the 11 ‐ 99 Foundation was founded to provide benefits and scholarships to officers and their families .
</item 15>

<item 16>
California Highway Patrol
These sites include nuclear power plants , government buildings , and key infrastructure sites . The CHP also maintains a SWAT team on 24 ‐ hour stand ‐ by to
respond to any terrorist activity . In September 2005 , the CHP sent its two Mobile Field Forces ( highly trained and equipped quick reaction / deployment teams
for civil disturbances and / or disasters ) to the Gulf Coast to assist in the aftermath of Hurricane Katrina . Before the United States National Guard arrived
, the CHP had four patrol helicopters over Marianna , Florida , more than eighty vehicles on the ground , and more than 200 officers and other staff , including
a SWAT team , deployed in New Orleans . The CHP also has officers assigned to drug task forces and other criminal investigative task forces throughout the state
, and maintains highly trained Warrant Service Teams ( WST ) throughout each of its Divisions . These teams serve high - risk felony arrest and search warrants
generated as a result of CHP investigations , and the WST assists local , state , and federal law enforcement agencies to serve the same type of high - risk
warrants . CHP investigators also work closely with agents of the State Bureau of Investigation , Office of the Attorney General .
</item 16>

<item 17>
California Highway Patrol
Contents ( hide ) 1 Highway patrol duties 2 Special responsibilities 3 Pay and pensions 4 Organization 4.1 Hierarchy 4.2 Field Organization 5 Rank structure 6
Traditions 7 Seven points of the CHP badge 8 Code of honor 9 Fallen officers 10 Mexico Liaison Unit 11 Scandals 11.1 Officer Peyer Scandal 11.2 Newhall incident
12 Mergers 13 Weapons 14 Vehicles 14.1 Origins 14.2 Motorcycles 14.3 Vehicles 14.4 Aircraft 15 Rogue officers 15.1 George Gwaltney 15.2 Craig Peyer 16 Media
references 17 Programs 17.1 Youth programs 17.2 Vehicle Theft Recognition and Awards Program 17.3 Other Programs 18 Origins of the California Highway Patrol 's
name 19 See also 20 References 20.1 Further reading 21 External links Highway Patrol duties ( edit ) The agency has jurisdiction over all California state
routes ( including all freeways and expressways ) , U.S. Highways , Interstate Highways and all public roads in unincorporated and incorporated parts of a
county .
</item 17>

<item 18>
California Highway Patrol
ESPN March 6 2008 Jump up ^ Game - warden shortage is about to get worse San Francisco Chronicle September 23 2007 Archived February 15 , 2012 , at the Wayback
Machine . Jump up ^ Lots of ocean , but few game wardens ! Sacramento Bee August 23 2007 Archived August 21 , 2007 , at the Wayback Machine . Jump up ^ Oregon
State Police Fish and Wildlife Division Archived 2012 - 07 - 31 at the Wayback Machine . Jump up ^ Division of Alaska Wildlife Troopers Jump up ^
http://smith-wessonforum.com/showthread.php?t=525162 ^ Jump up to : Mattos , Rick ( 2008 ) . California Highway Patrol . Charleston , SC : Arcadia Pub . ISBN
9780738556208 . Retrieved 2013 - 09 - 01 . Jump up ^ Carpenter , Susan ( 25 June 2013 ) . `` BMW 's R1200RT - P : Big , bad and packing heat '' . Los Angeles
Times . Retrieved 1 September 2013 .
</item 18>

<item 19>
California Highway Patrol
Vehicles ( edit ) This section needs expansion . You can help by adding to it . ( September 2013 ) Origins ( edit ) When motor vehicles in California were first
seen as needing legislation , law enforcement agencies began to patrol using motorcycles , cars and trucks . Motorcycle officers in 1920 Fresno , started a
group to assist each other and promote road safety - the Joaquin Valley Traffic Officer 's Association - led by Harry Wilson who they elected as president .
They renamed themselves the California Association of Highway Patrolmen in 1921 , and became the California Highway Patrol in 1927 under the auspices of the
Department of Motor Vehicles . Motorcycles ( edit ) A motorcycle sergeant on the San Tomas Expressway near Benton Avenue in Santa Clara , California . Through
the public competitive bidding process , the Harley - Davidson motorcycle was selected as the primary enforcement motorcycle for the California Highway Patrol
in 2013 . These replacement enforcement motorcycles will replenish the Department 's aging motorcycle fleet . In a cost - saving move , the CHP previously
deferred the purchase of replacement motorcycles and has not purchased enforcement motorcycles since January 14 , 2011 .
</item 19>

<item 20>
California Highway Patrol
As a result , approximately 20 percent of the current fleet has logged 100,000 plus miles -- well exceeding the manufacturer 's warranty . CHP 's motorcycle
program enhances public safety . Motorcycle officers are able to effectively enforce traffic laws in areas in which enforcement by four - wheel vehicles is
impractical . Motorcycles can access scenes of accidents and natural disasters more quickly and work commute traffic in way that is unique to the motorcycle .
Additionally , motorcycles play a special role in dignitary protection . The CHP has approximately 415 enforcement motorcycles working the roads throughout
California . The CHP purchased 121 of the Harley - Davidson enforcement motorcycles to replace motorcycles that have high mileage or have been damaged in
traffic collisions . As of June 2013 , approximately 22 percent of the CHP 's motorcycle fleet is over 100,000 miles with more than half of those over 125,000
miles . On average , a CHP enforcement motorcycle is driven 14,000 miles per year . The Harley - Davidson FLHTP Enforcement Motorcycle price per unit is
$28,381.00 . This includes a 3 year / 60,000 mile warranty that covers all service and repairs .
</item 20>
=== END ITEM id=005c8e48eeb85638 ===

=== ITEM id=566ba53442849437 ===
Gold sentences and facts:
Sentence 0: Stephanocereus is genus of cactus from Brazil, related to "Arrojadoa".
  Fact 0.0: Stephanocereus is a genus of cactus.
  Fact 0.1: Stephanocereus is from Brazil.
  Fact 0.2: Stephanocereus is related to "Arrojadoa".
Sentence 1:  They are mostly liana-forming plants of the Old World tropics, ranging from South China, Indonesia, Malaysia and the Philippines; westward to Madagascar (two species) and the Seychelles (one); southward to Australia (three) and New Caledonia (one); and northward to India (one) and Sri Lanka (one).
  Fact 1.0: The plants in this sentence are mostly liana-forming.
  Fact 1.1: The plants in this sentence are found in the Old World tropics.
  Fact 1.2: The plants in this sentence range from South China, Indonesia, Malaysia and the Philippines.
  Fact 1.3: The plants in this sentence range westward to Madagascar, with two species there.
  Fact 1.4: The plants in this sentence range westward to the Seychelles, with one species there.
  Fact 1.5: The plants in this sentence range southward to Australia, with three species there.
  Fact 1.6: The plants in this sentence range southward to New Caledonia, with one species there.
  Fact 1.7: The plants in this sentence range northward to India, with one species there.
  Fact 1.8: The plants in this sentence range northward to Sri Lanka, with one species there.

Retrieved items:
<item 1>
Nepenthes veitchii
Nepenthes veitchii ( or ; after James Veitch, nurseryman of the Veitch Nurseries), or Veitch's Pitcher-Plant, is a "Nepenthes" species from the island of
Borneo.

 The plant is widespread in north-western Borneo and can also be found in parts of Kalimantan.

 "Nepenthes veitchii" usually grows as an epiphyte, though the form from Bario seems to be strictly terrestrial and has not been observed to climb trees.
</item 1>

<item 2>
Nepenthes × kinabaluensis
Nepenthes × kinabaluensis , or the Kinabalu Pitcher-Plant, is the natural hybrid between "N. rajah" and "N. villosa".

 It was first collected near Kambarangoh on Mount Kinabalu, Borneo by Lilian Gibbs in 1910 and later mentioned by John Muirhead Macfarlane as ""Nepenthes" sp."

 in 1914.

 Although Macfarlane did not formally name the plant, he noted that "[a]ll available morphological details suggest that this is a hybrid between "N. villosa"
and "N. rajah"".

 It was finally described in 1976 by Shigeo Kurata as "N. × kinabaluensis".

 The name was first published in "Nepenthes of Mount Kinabalu", but was a "nomen nudum" at the time as it lacked an adequate description and information on the
type specimen.

 The name was subsequently published validly by Kurata in 1984.
</item 2>

<item 3>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 3>

<item 4>
Nepenthes tenax
Nepenthes tenax ( ; from Latin: "tenax" "tenacious") is a lowland species of tropical pitcher plant native to northern Queensland, Australia.

 It is the third "Nepenthes" species recorded from the continent and its second endemic species.

 "Nepenthes tenax" is closely related to the two other Australian "Nepenthes" species: "N. mirabilis" and "N. rowaniae".
</item 4>

<item 5>
Conophytum
Conophytum is a genus of South African and Namibian succulent plants that belong to the Aizoaceae family.

 The name is derived from the Latin “conus” (cone) and Greek “phytum” (plant).

 The plants are also known as knopies (buttons), waterblasies (water blisters), sphaeroids, conos, cone plants, dumplings, or button plants.
</item 5>

<item 6>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 6>

<item 7>
Nepenthes boschiana
Nepenthes boschiana ( ; after Johannes van den Bosch), or Bosch's Pitcher-Plant, is a tropical pitcher plant endemic to Borneo.

 It is most closely allied to "N. faizaliana".

 "Nepenthes borneensis" is considered a synonym of this species.

 "Nepenthes boschiana" has no known natural hybrids.

 No valid forms or varieties have been described.

 "Nepenthes boschiana" belongs to the loosely defined ""N. maxima" complex", which also includes, among other species, "N. chaniana", "N. epiphytica",
"N. eymae", "N. faizaliana", "N. fusca", "N. klossii", "N. maxima", "N. platychila", "N. stenophylla", and "N. vogelii".
</item 7>

<item 8>
The entries describe two Mexican semi-desert succulents, Echeveria setosa and E. elegans, and the genus Yucca: 40–50 arid-American and Caribbean shrubs and
trees with tough, sword-shaped leaves and flower panicles. Featured yuccas range from coastal U.S. and Caribbean habitats (Y. aloifolia) to California and Baja
(Hesperoyucca whipplei), Texas and northeastern Mexico (Y. rupic
</item 8>

<item 9>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 9>

<item 10>
Clinantheae
Clinantheae is a tribe (in the family Amaryllidaceae, subfamily Amaryllidoideae), where it forms part of the Andean clade, one of two American clades.

 The tribe was described in 2000 by Alan Meerow "et al." as a result of a molecular phylogenetic study of the American Amaryllidoideae.

 This demonstrated that the Stenomesseae tribe, including the type genus "Stenomesson" was polyphyletic.

 Part of the tribe segregated with the Eucharideae and were submerged into it, while the other part formed a unique subclade.

 Since the type species of "Stenomesson" was not part of the second sublclade it was necessary to form a new name for the remaining species together with the
other genera that remained.

 This was "Clinanthus", the oldest name for these species, and consequently the tribe Clinantheae.
</item 10>

<item 11>
The entries describe diverse plants and one crab genus. Mascarene Dictyosperma album, the wind-shedding “hurricane palm,” is widely cultivated but nearly
extinct in its native range. Canary Islands Adenocarpus viscosus grows above 1,800 m. Dregea vines occur in Africa and southern Asia; Duranta shrubs and trees
are ornamental, with D. erecta invasive in several regions. Tropical Dieffenbachia are popular houseplants
</item 11>

<item 12>
Nepenthes chaniana
Nepenthes chaniana ( ; after Datuk Chan Chew Lun, Managing Director of Natural History Publications (Borneo)) is a tropical pitcher plant species belonging to
the genus "Nepenthes".

 It is characterised by a dense indumentum of long, white hairs.

 Pitchers are cylindrical and mostly white to yellow in colouration.

 "Nepenthes chaniana" belongs to the loosely defined ""N. maxima" complex", which also includes, among other species, "N. boschiana", "N. epiphytica",
"N. eymae", "N. faizaliana", "N. fusca", "N. klossii", "N. maxima", "N. platychila", "N. stenophylla", and "N. vogelii".
</item 12>

<item 13>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 13>

<item 14>
Echeveria
Echeveria is a large genus of flowering plants in the Crassulaceae family, native to semi-desert areas of Central America, Mexico and northwestern South
America.
</item 14>

<item 15>
Stachys pycnantha
Stachys pycnantha is a species of flowering plant in the mint family known by the common name shortspike hedgenettle.

 It is native to California, where it is known from many types of mountain and foothill habitat.

 This mint produces several stems usually exceeding 60 centimeters in height.

 It is hairy and glandular and very aromatic.

 The leaves have lance-shaped or oval blades borne on short petioles.

 The inflorescence is usually a single cluster or interrupted series of a few clusters of flowers, with up to 12 flowers per cluster.

 The tubular corolla is up to a centimeter long and white to pink in color.

 It is borne in a hairy calyx of sepals.
</item 15>

<item 16>
Nepenthes
Nepenthes ( ), also known as tropical pitcher plants, is a genus of carnivorous plants in the monotypic family Nepenthaceae.

 The genus comprises roughly 150 species, and numerous natural and many cultivated hybrids.

 They are mostly liana-forming plants of the Old World tropics, ranging from South China, Indonesia, Malaysia and the Philippines; westward to Madagascar (two
species) and the Seychelles (one); southward to Australia (three) and New Caledonia (one); and northward to India (one) and Sri Lanka (one).

 The greatest diversity occurs on Borneo, Sumatra, and the Philippines, with many endemic species.

 Many are plants of hot, humid, lowland areas, but the majority are tropical montane plants, receiving warm days but cool to cold, humid nights year round.

 A few are considered tropical alpine, with cool days and nights near freezing.

 The name "monkey cups" refers to the fact that monkeys have been observed drinking rainwater from these plants.
</item 16>

<item 17>
Stephanocereus
Stephanocereus is genus of cactus from Brazil, related to "Arrojadoa".

 This genus was monotypic until "Pilosocereus luetzelburgii" was included here, resulting in the combination "Stephanocereus luetzelburgii".
</item 17>

<item 18>
A botanical survey covers African Huernia, whose carrion-scented flowers attract flies; Asian water vegetable Oenanthe javanica; and many plant genera,
families, and species, with California botanist Samuel Parish commemorated in plant names. Nepenthes comprises about 150 Old World tropical pitcher plants,
especially diverse in Borneo, Sumatra, and the Philippines; monkeys drink pitcher rainwater, and several Bornean species and hybrids are noted. Other highlights
include a
</item 18>

<item 19>
Robert Cantley
Robert Cantley is a conservationist and Managing Director of Borneo Exotics, a Sri Lankan-based plant nursery specialising in tissue-cultured and seed-grown
"Nepenthes" species and hybrids.

 Cantley has contributed to a number of papers on "Nepenthes".

 The species "Nepenthes robcantleyi", the natural hybrid "Nepenthes × cantleyi" and the cultivar "Nepenthes" 'Cantley's Red' are named after him.
</item 19>

<item 20>
Nepenthes is a genus of roughly 150 Old World tropical pitcher-plant species, richest in Borneo, Sumatra, and the Philippines; monkeys sometimes drink rainwater
from its pitchers. Bornean N. boschiana (with N. borneensis a synonym) is allied to N. faizaliana; N. chaniana has long white hairs and pale cylindrical
pitchers. N. × kinabaluensis, a cross of N. rajah and N. vil
</item 20>
=== END ITEM id=566ba53442849437 ===

=== ITEM id=b1e58bd4ffb5377b ===
Gold sentences and facts:
Sentence 0: The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US skyscraper.
  Fact 0.0: The Woolworth Building is at 233 Broadway, Manhattan, New York City.
  Fact 0.1: The Woolworth Building was designed by architect Cass Gilbert.
  Fact 0.2: The Woolworth Building was constructed between 1910 and 1912.
  Fact 0.3: The Woolworth Building is an early US skyscraper.
Sentence 1: 1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.
  Fact 1.0: 1 New York Plaza is an office building in New York City's Financial District.
  Fact 1.1: 1 New York Plaza was built in 1969.
  Fact 1.2: 1 New York Plaza is at the intersection of South and Whitehall Streets.

Retrieved items:
<item 1>
F. W. Woolworth Building (Watertown, New York)
The Woolworth Building is an historic building in Watertown, New York.

 It is a contributing building in the Public Square Historic District.

 Plans for the Woolworth Building were begun in 1916 by Frank W. Woolworth, the founder of the Woolworth's chain of department stores.
</item 1>

<item 2>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 2>

<item 3>
General Assembly House
The General Assembly House, colloquially called Shedifice by the members of parliament, was the first house of the New Zealand Parliament in Auckland.

 It was in use by Parliament from 1854 until 1864 during the time that Auckland was the capital of New Zealand.

 It was also used by the Auckland Provincial Council, with Auckland Province owning the building from 1858.

 After the abolition of the provincial government system, the building was used by government's survey department and was then used by Auckland University
College.

 The General Assembly House was demolished in 1917 to make way for Anzac Avenue.

 Today, a reserve adjacent to Parliament Street commemorates the location where New Zealand Parliament met initially.
</item 3>

<item 4>
Hyde Park Railroad Station
The Hyde Park Railroad Station is the former New York Central Railroad station located where Crum Elbow Creek flows into the Hudson River in Hyde Park, New
York.

 A one-story wooden station was first established by the Central at the spot in 1851 by the Hudson River Railroad, connecting New York City and Albany.

 It was replaced by the existing building, built in a combination of the Mission and Spanish Revival styles by Warren and Wetmore, the railroad's preferred
architects who had also designed Grand Central Terminal and the nearby Poughkeepsie station, in 1914.
</item 4>

<item 5>
New York Transportation Company
The New York Transportation Company (originally New York Electrical Vehicle Transportation Company) was a company incorporated in New Jersey in 1899 as the 'New
York Electrical Vehicle Transportation Company' which changed its name to the "New York Transportation Company" in 1902 and was wound up in 1936.

 From 1922 it was controlled by the 'Fifth Avenue Bus Securities Corporation' which was incorporated in Delaware in 1922 which was controlled by The Omnibus
Corporation also incorporated in Delaware.
</item 5>

<item 6>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 6>

<item 7>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 7>

<item 8>
Ware's Department Store
Ware’s Department Store is a historic building located in the city of New Rochelle in Westchester County, New York and is significant for both architectural and
commercial reasons.

 Ware's was Westchester’s first and, for many years, largest department store, and was prominently located on New Rochelle’s fashionable Main Street.

 The store operated from 1881 to the late 1930s, when the property was sold to the retailer Bloomingdale's to serve as their first suburban department store
location.

 Not only was Ware's a key place in New Rochelle during its 20th-century boom years, its founder and owner, Howard R. Ware was a leading figure in the rapidly
growing community as well.

 Ware first moved to New Rochelle from Massachusetts at the age of 13 and began to work as a clerk.

 In 1881 he became partner in the firm of Ware & Sheffield, which eventually became a stock company in 1913.

 renamed He was a director and vice president of the National City Bank of New Rochelle, a founder and first president of the local Y.M.C.A. from 1899 to 1916,
and an active member of St.
</item 8>

<item 9>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 9>

<item 10>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 10>

<item 11>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 11>

<item 12>
HSBC Building (Hong Kong)
HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC
Holdings.

 It is located along the southern side of Statue Square near the location of the old City Hall, Hong Kong (built in 1869, demolished in 1933).

 The previous HSBC building was built in 1935 and pulled down to make way for the current building.

 The address remains as 1 Queen's Road Central (the north facing side of the building was served by Des Voeux Road, which was seashore, making Queen's Road was
the main entrance, in contrast to modern day that usually accessed the bank from Des Voeux Road).

 The building can be reached from Exit K of Central MTR Station and facing Statue Square.
</item 12>

<item 13>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 13>

<item 14>
655 Park Avenue
655 Park Avenue is a Georgian-style co-op residential building on Manhattan's Upper East Side, located on Park Avenue between 67th Street and 68th Street,
adjacent to the Park Avenue Armory.

 It was developed in 1924 by Dwight P. Robinson & Company.

 The building at 655 Park Avenue was designed by architects James Edwin Ruthven Carpenter, Jr., often referred to by the initials "J.E.R. Carpenter", and Mott
B. Schmidt.

 Carpenter is considered the leading architect for luxury residential high-rise buildings in New York City in the early 1900s, while Schmidt is known for his
buildings in the American Georgian Classical style, including Sutton Place and houses for New York City's society figures and business elite.
</item 14>

<item 15>
Westchester Avenue (NYW&amp;B station)
Westchester Avenue is a former railroad station located in the borough of the Bronx in New York City, partially suspended over Amtrak's busy Northeast Corridor
line.

 It was built in 1908 with rich terra cotta detailing to a design by Cass Gilbert, who would later employ similar terra cotta detailing in his 1910 design for
the Woolworth Building.

 Train service to the station ceased in 1937, and as of 2014 the station was a ruin in poor condition.
</item 15>

<item 16>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 16>

<item 17>
Woolworth Building
The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US
skyscraper.

 The original site for the building was purchased by F. W. Woolworth and his real estate agent Edward J. Hogan by April 15, 1910, from the Trenor Luther Park
Estate and other owners for $1.65 million.

 By January 18, 1911, Woolworth and Hogan had acquired the final site for the project, totaling $4.5 million.

 More than a century after its construction, it remains, at 241.4 m , one of the 100 tallest buildings in the United States as well as one of the 30 tallest
buildings in New York City.

 It has been a National Historic Landmark since 1966, and a New York City landmark since 1983.
</item 17>

<item 18>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 18>

<item 19>
New Roc City
New Roc City, also known as New Rochelle Center, is an entertainment, retail and residential complex in the Downtown section of the city of New Rochelle in
Westchester County, New York.

 It is located at 33 LeCount Place, between Main Street North and Main Street South.

 The center was built on the site of the former New Rochelle Mall which closed in 1992.
</item 19>

<item 20>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 20>
=== END ITEM id=b1e58bd4ffb5377b ===

=== ITEM id=7634591634438c5f ===
Gold sentences and facts:
Sentence 0: People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation 's DRTV campaigns .
  Fact 0.0: People's Postcode Lottery has a number of celebrity 'ambassadors'.
  Fact 0.1: In March 2018, the celebrity ambassadors of People's Postcode Lottery included David Attenborough.
  Fact 0.2: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Clare Balding.
  Fact 0.3: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Brian Blessed.
  Fact 0.4: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Judi Dench.
  Fact 0.5: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Shobna Gulati.
  Fact 0.6: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Tim Healy.
  Fact 0.7: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Stephen Jardine.
  Fact 0.8: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Ellen MacArthur.
  Fact 0.9: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Aggie MacKenzie.
  Fact 0.10: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Carey Mulligan.
  Fact 0.11: In March 2018, the celebrity ambassadors of People's Postcode Lottery included John Stapleton.
  Fact 0.12: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Emma Thompson.
  Fact 0.13: Fiona Phillips became an ambassador for People's Postcode Lottery at the end of 2012.
  Fact 0.14: Fiona Phillips was leading People's Postcode Lottery's DRTV campaigns.

Retrieved items:
<item 1>
People's Postcode Lottery
Contents ( hide ) 1 History 2 Process 3 Beneficiaries 4 Ambassadors 5 Postcode Challenge 6 Sponsorship 7 References 8 External links History ( edit ) The
Postcode Lottery format was introduced by the Dutch company Novamedia BV , which launched its first postcode lottery in the Netherlands in 1989 . Novamedia now
runs six lotteries using cause marketing : Nationale Postcode Loterij , Vrienden Loterij and BankGiro Loterij in the Netherlands , Svenska Postkod Lotteriet in
Sweden , People 's Postcode Lottery in Great Britain and , since July 2016 , Deutsche Postcode Lotterie in Germany . Together , they claim to have contributed
over € 7.9 billion to charitable organisations around the world . People 's Postcode Lottery was launched in the north of England in 2005 as a pilot scheme .
After a successful launch , it expanded into Scotland in 2007 and Wales in July 2010 . The lottery uses cause marketing , claiming to have been established to
raise money for charity and to increase awareness of the work of the various charities and causes supported by its players .
</item 1>

<item 2>
People's Postcode Lottery
References ( edit ) Jump up ^ Gambling Commission Account details Jump up ^ Novamedia Website , About Charity Lotteries section Jump up ^ People 's Postcode
Lottery - Charities webpage Jump up ^ People 's Postcode Lottery - Ambassadors webpage External links ( edit ) Official website Retrieved from ``
https://en.wikipedia.org/w/index.php?title=People%27s_Postcode_Lottery&oldid=836422769 '' Categories : Lotteries in the United Kingdom 2005 establishments in
the United Kingdom Hidden categories : All articles with unsourced statements Articles with unsourced statements from March 2018 Articles lacking sources from
November 2017 All articles lacking sources Articles with a promotional tone from January 2017 All articles with a promotional tone Use dmy dates from September
2014 Use British English from September 2014 Articles with unsourced statements from October 2012 Talk Contents About Wikipedia Add links This page was last
edited on 14 April 2018 , at 18 : 44 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using
this site , you agree to the Terms of Use and Privacy Policy .
</item 2>

<item 3>
People's Postcode Lottery
Beneficiaries ( edit ) A minimum of 32 % goes to various trusts , which in turn provide funding to charities and community projects across Great Britain and
internationally . As an external lottery manager , People 's Postcode Lottery manages several society lotteries promoted by different charities . Over 4,000
causes have received support . Ambassadors ( edit ) People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included
David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey
Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation
's DRTV campaigns . Presenters Judie McCourt , Danyl Johnson , Jeff Brazier and Matt Johnson visit People 's Postcode Lottery winners to present them with their
cheques , attend Postcode Million events and take part in People 's Postcode Lottery advertising campaigns .
</item 3>

<item 4>
People's Postcode Lottery
Postcode Challenge ( edit ) From 2008 to 2010 , People 's Postcode Lottery sponsored Postcode Challenge , a quiz show hosted by Angus Purden on STV .
Sponsorship ( edit ) Novamedia has worked with a number of leading TV production companies and public and commercial broadcasters to support the promotion of
its lotteries . Novamedia inspired and paid Endemol to produce TV game shows such as Deal or No Deal and 1 vs 100 .
</item 4>

<item 5>
People's Postcode Lottery
People 's Postcode Lottery - wikipedia People 's Postcode Lottery Jump to : navigation , search This article does not cite any sources . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( November 2017 ) ( Learn how and when to remove this
template message ) This article contains content that is written like an advertisement . Please help improve it by removing promotional content and
inappropriate external links , and by adding encyclopedic content written from a neutral point of view . ( January 2017 ) ( Learn how and when to remove this
template message ) People 's Postcode Lottery is a subscription lottery in Great Britain , run by Postcode Lottery Limited ( Gambling Commission licence numbers
000 - 000829 - N - 102511 and 000 - 000829 - R - 10251 ) .
</item 5>

<item 6>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 6>

<item 7>
Draft lottery (1969)
Among men with the same birthdate , the order of induction was determined by the ranks of the first letters of their last , first , and middle names . Anyone
with initials `` JJJ '' would have been first within the shared birthdate , followed by `` JGJ '' , `` JDJ '' , and `` JXJ '' ; anyone with initials `` VVV ''
would have been last . SSS Draft scatterplot of the days of the year ( horizontal ) and their lottery numbers ( vertical ) . December birthdays ( far right )
were assigned many low numbers ( bottom ) , representing early induction , and few high numbers ( top ) . People soon noticed that the lottery numbers were not
distributed uniformly over the year . In particular , November and December births , or dates 306 to 366 , were assigned mainly to lower draft numbers
representing earlier calls to serve ( see figure ) . This led to complaints that the lottery was not random as the legislation required . Analysis of the
procedure suggested that mixing 366 capsules in the shoe box did not mix them sufficiently before dumping them into the jar .
</item 7>

<item 8>
List of owners of English football clubs
$36 M MYA Cosmetic Surgery Construction Keepmoat Fleetwood Town Andy Pilley ( 98 % ) BES Group Gillingham Paul Scally Milton Keynes Dons Pete Winkelman InterMK
Group Northampton Town David Anthony Cardoza Anthony Michael Cardoza Deborah Jones Trustees of Stuart Wilson Oldham Athletic Simon Corney ( 97 % ) Oxford United
Ian Lenagan Peterborough United Darragh MacAnthony Property Investment Rochdale Chris Dunphy Plymouth Argyle James Brent Portsmouth Michael Eisner $1 B Media ;
former CEO of The Walt Disney Company ; Tornante Rotherham United Tony Stewart 49 % J Stewart 46 % R Stewart 5 % $180 M Lighting industry Scunthorpe United
Peter Swann and family $445 M Retail ; live entertainments ; horse racing Shrewsbury Town Roland Wycherley Southend United Ron Martin Property Walsall Jeff
Bonser Wigan Athletic Dave Whelan 17 !
</item 8>

<item 9>
People's Postcode Lottery
In 2017 Novamedia BV threatened to sue the Free Postcode Lottery ( an alternative free service which raises money through advertising and offers daily prizes to
registered users ) on the basis that they were `` passing themselves off '' as the People 's Postcode Lottery . This claim was made in spite of the fact that
the free Postcode lottery was completely free while the Peoples Postcode lottery is a paid for subscription service . Process ( edit ) People 's Postcode
Lottery is a subscription lottery . Players sign up to pay monthly in advance by direct debit or debit card . There are ten draws each month with prizes every
day . A player 's tickets are based on their playing postcode , which is most commonly their home postcode . A given postcode in Britain will usually represent
a group of houses . If more than one resident has tickets in a winning postcode , all playing neighbours collect prizes . In accordance with restrictions under
the Gambling Act 2005 , the maximum amount which can be won by a single ticket is £ 400,000 or 10 % of the total draw proceeds .
</item 9>

<item 10>
People's Postcode Lottery
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 10>
=== END ITEM id=7634591634438c5f ===
