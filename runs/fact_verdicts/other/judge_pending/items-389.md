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

=== ITEM id=a0f8f8a6d8eab66b ===
Gold sentences and facts:
Sentence 0: The Pan-American Highway is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) , called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World Records , the Pan-American Highway is the world 's longest `` motorable road '' . However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all - terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea .
  Fact 0.0: The Pan-American Highway is a network of roads.
  Fact 0.1: The Pan-American Highway measures about 30,000 kilometres (19,000 mi) in total length.
  Fact 0.2: The Pan-American Highway has a rainforest break of approximately 160 km (100 mi).
  Fact 0.3: The rainforest break of the Pan-American Highway is called the Darién Gap.
  Fact 0.4: Apart from the Darién Gap, the Pan-American Highway links almost all of the Pacific coastal countries of the Americas.
  Fact 0.5: The Pan-American Highway links those countries in a connected highway system.
  Fact 0.6: According to Guinness World Records, the Pan-American Highway is the world's longest 'motorable road'.
  Fact 0.7: Because of the Darién Gap, it is not possible to cross between South America and Central America with conventional highway vehicles.
  Fact 0.8: Without an all-terrain vehicle, it is necessary to go around the terrestrial stretch of the Darién Gap by sea.

Retrieved items:
<item 1>
Pan-American Highway
The Independent ( UK ) . Retrieved 3 August 2010 . Sources ( edit ) Plan Federal Highway System , New York Times May 15 , 1932 page XX7 Reported from the Motor
World , New York Times January 26 , 1936 page XX6 Hemisphere Road is Nearer Reality , New York Times January 7 , 1953 page 58 1997 -- 98 AAA Caribbean , Central
America and South America map Popular Mechanics , March 1943 , Longest Road In The World External links ( edit ) Media related to Pan-American Highway at
Wikimedia Commons Pan-American Highway travel guide from Wikivoyage Geographic data related to Pan-American Highway at OpenStreetMap Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pan-American_Highway&oldid=838034809 '' Categories : Pan-American Highway Hidden categories : Articles containing
French - language text Articles containing Portuguese - language text Articles containing Spanish - language text Webarchive template wayback links CS1 Spanish
- language sources ( es ) All articles with dead external links Articles with dead external links from March 2018 Articles with permanently dead external links
Pages using div col with deprecated parameters All articles with unsourced statements Articles with
</item 1>

<item 2>
Pan-American Highway
The road had formerly ended at Cañita , Panama , 110 miles ( 180 km ) north of its current end . United States government funding was particularly significant
to complete the high - level Bridge of the Americas over the Panama Canal , during the years when the canal was administered by the United States . Belize was
supposedly included in the route at one time , after it switched to driving on the right . Prior to independence , as British Honduras , it was the only Central
American country to drive on the left side of the road . Darién Gap ( edit ) Map of the Darién Gap and the break in the Pan-American Highway between Yaviza ,
Panama and Turbo , Colombia Main article : Darién Gap The Pan-American Highway is interrupted between Panama and Colombia by a 100 km ( 60 mi ) stretch of
marshland known as the Darién Gap . The highway terminates at Turbo , Colombia and Yaviza , Panama . Because of swamps , marshes , and rivers , construction
would be very expensive . Efforts have been made for decades to eliminate the gap in the Pan-American highway , but have been controversial .
</item 2>

<item 3>
Pan-American Highway
Travelers would then be able to ferry from Key West to Havana , drive to the eastern tip of Cuba , ferry to Haiti , drive through Haiti and the Dominican
Republic , and ferry again to Puerto Rico . Included in this system would also be a ferry from the western tip of Cuba to the Yucatán Peninsula . Mexico has
already surveyed a route which will run across the Yucatán , Campeche , and Chiapas to San Cristobal de Las Casas , on the Pan American Highway . ( `` The Pan
American Highway System '' by Travel Division Pan American Union , Washington D.C. October 1947 ) Art and culture ( edit ) Travel writer Tim Cahill wrote a book
, Road Fever , about his record - setting 24 - day drive from Ushuaia in the Argentine province of Tierra del Fuego to Prudhoe Bay in the U.S. state of Alaska
with professional long - distance driver Garry Sowerby , much of their route following the Pan-American Highway . In the British motoring show Top Gear , the
presenters drove on a section of the road in their off - road vehicles in the Bolivian Special .
</item 3>

<item 4>
Pan-American Highway
Panamericana -- Pan American Highway -- in Pichincha , Ecuador , near Cashapamba Panamericana -- northern Peru near Pacasmayo Panamericana near Puerto De Lomas
, Peru Panamericana in the Atacama Desert northern Chile GMC Suburban traveled all of the Pan-American Highway . Patagonia , Chile . Panamericana - Pan American
Highway - in the Cordillera de los Andes , southern Ecuador , near to Catacocha , 2500m / 8000 ft Elev . National Route 7 -- Pan-American Highway in Junín ,
Buenos Aires , Argentina See also ( edit ) CANAMEX Corridor Continental 1 Trans - Siberian Highway Buenos Aires References ( edit ) Jump up ^ French : Route /
Autoroute Panaméricaine / Transaméricaine , Portuguese : Rodovia / Auto - estrada Pan-americana , Spanish : Autopista / Carretera / Ruta Panamericana Jump up ^
`` A Gap in the Andes : Image of the Day '' . earthobservatory.nasa.gov. 2015 - 04 - 02 .
</item 4>

<item 5>
Pan-American Highway
Pan-American Highway - wikipedia Pan-American Highway Jump to : navigation , search `` Panamericana '' redirects here . For the film , see Panamericana ( film )
. Not to be confused with CANAMEX Corridor . The Pan-American Highway from Prudhoe Bay , U.S.A. to Quellón , Chile and Ushuaia , Argentina , with official and
unofficial routes shown in South America , and a few selected unofficial routes shown through the United States and Canada as they existed in the early 1960 's
. In 1966 the new U.S. Interstate highway system brought official status to most previously unofficial routes in the lower 48 states . The Pan-American Highway
is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) ,
called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World
Records , the Pan-American Highway is the world 's longest `` motorable road '' .
</item 5>

<item 6>
Pan-American Highway
They barely succeeded in thrashing a passage through the extreme terrain . In 1979 a team led by Mark Smith drove standard production CJ7 - model Jeeps from
South to North , traversing the Gap - with difficulty . In June 1984 , Loren and Patty Upton took 741 days slogging , winching , chopping and digging their way
through the inhospitable jungles of the Darién Gap . One proposed option to bridge the gap is a short ferry link from Colombia to a new ferry port in Panama ,
with an extension of the existing Panama highway that would complete the highway without violating these environmental concerns . Southern section ( edit ) Main
article : Pan-American Highway ( South America ) A Vía PanAm shield sign is sometimes found on routes in South American countries ( such as Chile ) associated
with the Pan-American Highway . Sculpture of a native man standing at the entrance of Fusagasugá , Colombia , over the Highway 40 . Colombia and Venezuela (
edit ) The southern part of the highway begins in northwestern Colombia , from where it follows Colombia Highway 62 to Medellín .
</item 6>

<item 7>
Pan-American Highway
However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all
- terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea . The Pan-American Highway passes through many diverse climates and
ecological types , from dense jungles , to arid deserts , some of which are passable only during the dry season , and in many regions driving is occasionally
hazardous .
</item 7>

<item 8>
Pan-American Highway
In 2003 , Kevin Sanders , a long - distance rider , broke the Guinness World Record for the fastest traversal of the highway by motorcycle in 34 days . Photo
gallery ( edit ) The northern end of the Pan-American Highway at Deadhorse , Alaska Interstate 25 ( Pan-American Freeway ) approaching the Big I interchange in
Albuquerque , New Mexico , USA Pan-American Highway through San Martin , El Salvador . Another view of the Pan-American Highway in El Salvador . Pan-American
Highway in El Salvador between Lourdes and Santa Ana ; this flat 1.5 km long straight section can be used as an airstrip and it was used during El Salvador
Civil War . Highway in Guanacaste , Costa Rica ( going towards the Nicaraguan border , still many kilometres away . ) Pan-American Highway in Tres Rios , Costa
Rica , right before the toll plaza ( about 337 more km to go until the Panamanian border ) .
</item 8>

<item 9>
Pan-American Highway
Contents ( hide ) 1 Development and construction 2 Countries served 3 Hemispheric overview 4 Northern section 4.1 Alaska , Canada and the contiguous 48 states
of the United States 4.2 Mexico 4.3 Central America 5 Darién Gap 6 Southern section 6.1 Colombia and Venezuela 6.2 Ecuador , Peru , Chile , Argentina and
Paraguay 6.3 Brazil and Uruguay 6.4 Guyana , Suriname and French Guyana 7 West Indies section 8 Art and culture 9 Photo gallery 10 See also 11 References 12
Sources 13 External links Development and construction ( edit ) The concept of an overland route from one tip of the Americas to the other was originally
proposed at the First Pan-American Conference in 1889 as a railroad ; however , this proposal was never realized . The idea of building a highway emerged at the
Fifth International Conference of American States in 1923 . The first conference regarding construction of the highway occurred on October 5 , 1925 .
</item 9>

<item 10>
Pan-American Highway
The first conference regarding construction of the highway occurred on October 5 , 1925 . Finally , on July 29 , 1937 , Argentina , Bolivia , Chile , Colombia ,
Costa Rica , El Salvador , Guatemala , Honduras , Mexico , Nicaragua , Panama , Peru , Canada , and the United States signed the Convention on the Pan-American
Highway , whereby they agreed to speedy construction , by all adequate means . In 1950 , Mexico became the first Latin American country to complete its portion
of the highway . Countries served ( edit ) Map of the Alaska Highway portion ( in red ) of the Pan-American Highway system . The Northern Pan-American Highway
travels through 9 countries : Canada ( unofficial ) United States ( interstate system official ) Mexico Guatemala El Salvador Honduras Nicaragua Costa Rica
Panama The Southern Pan-American Highway travels through 8 countries : Suriname Guyana Venezuela Colombia Ecuador Peru Chile Argentina Important spurs also lead
into 4 countries : Bolivia Brazil Paraguay Uruguay Hemispheric overview ( edit ) The Pan-American Highway system is physically mostly complete and extends in de
facto terms from Prudhoe Bay , Alaska , in North America to the lower reaches of South America .
</item 10>
=== END ITEM id=a0f8f8a6d8eab66b ===

=== ITEM id=d2d5efe7afd36a01 ===
Gold sentences and facts:
Sentence 0: Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.
  Fact 0.0: Age of Chance was a British alternative rock-dance crossover band.
  Fact 0.1: Age of Chance was from Leeds, England.
  Fact 0.2: Age of Chance was active from 1985 to 1991.
Sentence 1: Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.
  Fact 1.0: Vector was a rock band.
  Fact 1.1: Vector was formed in Sacramento, California.
  Fact 1.2: Vector was formed in the early 1980s.
  Fact 1.3: Vector was formed by Jimmy Abegg.
  Fact 1.4: Vector was formed by Steve Griffith.
  Fact 1.5: Vector was formed by Charlie Peacock.

Retrieved items:
<item 1>
AES+F
AES+F is an artist collective of four Russian artists: Tatiana Arzamasova (1955), Lev Evzovich (1958), Evgeny Svyatsky (1957), and Vladimir Fridkes (1956).

 It was first formed as AES Group in 1987 by Arzamasova, Evzovich, and Svyatsky, becoming AES+F when Fridkes joined in 1995.

 The collective works in photography, video, installation, and animation, as well as more traditional media, such as painting, drawing, and sculpture.

 AES+F's early work included performance, installation, painting, and illustration.

 Well known for their monumental video-art installations that Gareth Harris describes as "monumental painting set in motion", AES+F create grand visual
narratives that explore contemporary global values, vices and conflicts.
</item 1>

<item 2>
Transstadial transmission
Transstadial transmission occurs when a pathogen remains with the vector from one life stage ("stadium") to the next.

 For example, the bacteria "Borrelia burgdorferi", the causative agent for Lyme disease, infects the tick vector as a larva, and the infection is maintained
when it molts to a nymph and later develops as an adult.

 This type of transmission is seen in other parasites like viruses or "Rickettsia".

 In addition to ticks, mites are another common vector.

 Some sources consider transstadial transmission a type of horizontal transmission, whereas other sources consider it vertical or partial vertical transmission.
</item 2>

<item 3>
Townes–Brocks syndrome is a rare genetic disease affecting both sexes, identified in 1972 by Philip Townes and Eric Brocks. North American first-peopling novels
reflect archaeological discoveries and coastal-migration theories. Describing functions approximate nonlinear control systems and help analyze limit cycles.
Founder effects reduce genetic diversity in small new populations, potentially driving divergence or speciation. The East–West Pole divide contrasts nativist
and empiricist cognitive theories, though it is oversimplified. Digital ecology views
</item 3>

<item 4>
The entries cover games across several eras and genres: Japan-only 1989 Famicom game *A Week of Garfield*, based on the comic; *Kill Doctor Lucky*, a humorous
1996 board game that won a 1997 Origins Award; Sid Sackson’s dice-risk racing game *Can’t Stop* (1980; reprinted 2007, iOS 2012); 2003 light war game *Attack!*,
also an Origins Award winner; the luck-based
</item 4>

<item 5>
Word2vec
Word2vec is a group of related models that are used to produce word embeddings.

 These models are shallow, two-layer neural networks that are trained to reconstruct linguistic contexts of words.

 Word2vec takes as its input a large corpus of text and produces a vector space, typically of several hundred dimensions, with each unique word in the corpus
being assigned a corresponding vector in the space.

 Word vectors are positioned in the vector space such that words that share common contexts in the corpus are located in close proximity to one another in the
space.
</item 5>

<item 6>
The material covers science-fiction books, writers, conventions, and awards. Peter Darvill-Evans’s *Deceit* features the Seventh Doctor, Ace, Bernice, and
Abslom Daak. Australian author Damien Broderick wrote about generation time machines, coined “virtual reality” in fiction, and examined the technological
Singularity. Readercon is a Boston-area convention focused on written speculative fiction; the James Tiptree Jr. Award recognizes works exploring gender.
William Gibson pioneered
</item 6>

<item 7>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 7>

<item 8>
A Wind in the Door
A Wind in the Door is a young adult science fantasy novel by Madeleine L'Engle.

 It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
</item 8>

<item 9>
Jerry Adams
Jerry McKee Adams, FAA, FRS (born 17 June 1940) is an Australian-American molecular biologist whose research into the genetics of haemopoietic differentiation
and malignancy, led him and his wife, Professor Suzanne Cory, to be the first two scientists to pioneer gene cloning techniques in Australia, and to
successfully clone mammalian genes.
</item 9>

<item 10>
Cicaré CK.1
The Cicaré CK.1 (originally, the CH.III Colibrí) was a light helicopter developed in Argentina in the 1970s.

 It was a small, single-rotor aircraft of pod-and-boom configuration with a fully enclosed bubble canopy that could seat three people side-by-side.

 Cicaré's previous helicopter designs had attracted the attention of the Argentine Air Force, which in 1974 contracted him to develop a light helicopter for
training and also marketed for agricultural use.

 A prototype, registered "LV-X62" flew in September 1976, and the Air Force placed an order for five pre-production machines.

 However, development was terminated at this point.
</item 10>

<item 11>
Chao (Sonic)
Chao ( ; Japanese: チャオ ) are fictional life forms in the "Sonic the Hedgehog" video game series published by Sega.

 They are small, childlike creatures that go through a complex life cycle and exist in several visual forms depending on how they are raised.

 Developer Sonic Team incorporated Chao into the games to encourage players to explore levels and support the good–evil dichotomy of "Sonic Adventure 2".
</item 11>

<item 12>
Christopher Evans (author)
Christopher Evans (born 1951 in Tredegar, Wales) is a British science fiction writer and children's author.

 His novels include "Capella's Golden Eyes" (1980), "The Insider" (1981), "Mortal Remains" (1995) and "Ice Tower" (2000).

 He is the co-editor (with Robert Holdstock) of three original SF anthologies, "Other Edens" (1987), "Other Edens II" (1988) and "Other Edens III" (1989).
</item 12>

<item 13>
Age of Chance
Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.

 They were perhaps most known for their mutant metallic cover of Prince's "Kiss" which topped the UK Indie Chart in 1986, and peaked at No. 50 in the UK Singles
Chart in January the following year.

 Despite signing for major label Virgin, and being favourites with the UK music press, they never enjoyed a major hit in the UK, although "Don't Get Mad… Get
Even" reached No. 8 on the US "Billboard" Hot Dance/Club Play chart.
</item 13>

<item 14>
New Valley LLC
New Valley LLC is an investment company owned by Vector Group.

 Western Union was renamed New Valley in the early 1990s as the corporate parent of all Western Union related businesses.

 In 1994, New Valley sold its Western Union businesses to First Financial Management (later acquired by First Data) for $1.2 Billion.

 After more than 100 years of being a publicly traded entity, New Valley became a wholly owned subsidiary of Vector Group on December 13, 2005 when Vector Group
acquired the remaining 42.3% of New Valley's common shares that it did not already own.

 New Valley presently has a 70% stake in Douglas Elliman Realty, the largest residential real estate brokerage in the New York metropolitan area.

 The company also has stakes in various hotels and golf courses in the United States.

 In conjunction with the spin-off of its Ladenburg Thalmann subsidiary New Valley retained a 7.6% stake in Ladenburg Thalmann Financial Services, an investment
bank and stock brokerage based in Miami.
</item 14>

<item 15>
Multivariate random variable
In probability, and statistics, a multivariate random variable or random vector is a list of mathematical variables each of whose value is unknown, either
because the value has not yet occurred or because there is imperfect knowledge of its value.

 The individual variables in a random vector are grouped together because they are all part of a single mathematical system — often they represent different
properties of an individual statistical unit.

 For example, while a given person has a specific age, height and weight, the representation of these features of "an unspecified person" from within a group
would be a random vector.

 Normally each element of a random vector is a real number.
</item 15>

<item 16>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 16>

<item 17>
*The 39 Clues: Doublecross*, the series’ fourth installment, follows a divided Cahill family. Ian Kabra’s leadership is challenged by a coup led by the Outcast,
who forces the family to avert historical disasters; revelations include Grace’s cruelty and the Outcast’s identity as Nathaniel Hartford.

*Net Force Explorers* is a Tom Clancy–Steve Pieczenik young-adult spin-off; titles listed include *Deathworld*, *Safe House*,
</item 17>

<item 18>
Vector (band)
Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.

 The band had several drummers over the years, including Aaron Smith and Bruce Spencer, both of whom also played drums for The 77s.
</item 18>

<item 19>
Vektroid
Ramona Andra Xavier (born August 19, 1992, known by her primary alias Vektroid) is an American electronic musician from Portland, Oregon.

 She has released music under her primary Vektroid alias, as well as others, such as dstnt, Laserdisc Visions, New Dreams Ltd., Macintosh Plus, Virtual
Information Desk, and PrismCorp Virtual Enterprises.

 Xavier played a prominent role in the popularization of the vaporwave subgenre with the release of her only studio album under her Macintosh Plus alias,
"Floral Shoppe", in 2011.

 The album helped popularize the vaporwave genre throughout the Internet.

 Since then, she has continued to release music through Bandcamp and other online platforms, and has recently collaborated with rapper Siddiq on two albums,
"Midnight Run" and "Palacio Del Rio" (both from 2016).
</item 19>

<item 20>
Management consulting uses external expertise to improve organizations. Biocommunication is sign-mediated interaction within or between species. Imhoff tanks
separate sewage settling from anaerobic sludge digestion. Open information extraction converts text into structured propositions. Tradition criticism traces
biblical traditions from oral origins to written form. Soil mechanics analyzes soil behavior for engineering. Multivariate random variables group related
unknown quantities. Word2vec learns contextual word vectors. Interrupt vector tables map requests to handler addresses. Statistical inference estimates or tests
population properties from samples
</item 20>
=== END ITEM id=d2d5efe7afd36a01 ===

=== ITEM id=5c3cb78d630c7f14 ===
Gold sentences and facts:
Sentence 0: Dollree Mapp was an employee in the illegal gambling rackets dominated by Cleveland rackets kingpin Shon Birns . On May 23 , 1957 , police officers in Cleveland , Ohio , received an anonymous tip by phone that Virgil Ogletree , a numbers operator who was wanted for questioning in the bombing of rival numbers racketeer and future boxing promoter Don King 's home three days earlier , might be found at Mapp 's house , as well as illegal betting slips and equipment employed in the `` California Gold '' numbers operation set up by Mapp 's boyfriend Edward Keeling . Three officers went to the home and asked for permission to enter , but Mapp , after consulting her lawyer by telephone , refused to admit them without a search warrant . Two officers left , and one remained , watching the house from across the street .
  Fact 0.0: Dollree Mapp was an employee in the illegal gambling rackets.
  Fact 0.1: The illegal gambling rackets were dominated by Cleveland rackets kingpin Shon Birns.
  Fact 0.2: On May 23, 1957, police officers in Cleveland, Ohio, received an anonymous tip by phone.
  Fact 0.3: The anonymous tip said Virgil Ogletree might be found at Dollree Mapp's house.
  Fact 0.4: Virgil Ogletree was a numbers operator.
  Fact 0.5: Virgil Ogletree was wanted for questioning in the bombing of Don King's home three days before the tip.
  Fact 0.6: Don King was a rival numbers racketeer.
  Fact 0.7: Don King was a future boxing promoter.
  Fact 0.8: The anonymous tip said illegal betting slips might be found at Dollree Mapp's house.
  Fact 0.9: The anonymous tip said equipment employed in the "California Gold" numbers operation might be found at Dollree Mapp's house.
  Fact 0.10: The "California Gold" numbers operation was set up by Dollree Mapp's boyfriend Edward Keeling.
  Fact 0.11: Edward Keeling was Dollree Mapp's boyfriend.
  Fact 0.12: Three officers went to Dollree Mapp's home.
  Fact 0.13: The three officers asked for permission to enter the home.
  Fact 0.14: Dollree Mapp consulted her lawyer by telephone.
  Fact 0.15: Dollree Mapp refused to admit the officers without a search warrant.
  Fact 0.16: Two officers left.
  Fact 0.17: One officer remained, watching the house from across the street.

Retrieved items:
<item 1>
Mapp v. Ohio
Illinois ( 1990 ) Good - faith exception United States v. Leon ( 1984 ) Massachusetts v. Sheppard ( 1984 ) Illinois v. Krull ( 1987 ) Herring v. United States (
2009 ) Davis v. United States ( 2011 ) Independent source Segura v. United States ( 1984 ) Murray v. United States ( 1988 ) Inevitable discovery Nix v. Williams
( 1984 ) Attenuation Wong Sun v. United States ( 1963 ) Utah v. Strieff ( 2016 ) No - knock searches Hudson v. Michigan ( 2006 ) Use outside criminal trials
Kaufman v. United States ( 1969 ) United States v. Calandra ( 1974 ) Stone v. Powell ( 1976 ) INS v. Lopez - Mendoza ( 1984 ) Pennsylvania Board of Probation
and Parole v. Scott ( 1998 ) Civil suit Federal Bivens v. Six Unknown Named Agents ( 1971 ) Anderson v. Creighton ( 1987 ) State 42 U.S.C.
</item 1>

<item 2>
Mapp v. Ohio
Place ( 1983 ) United States v. Sharpe ( 1985 ) Seizure of premises awaiting warrant Illinois v. McArthur ( 2001 ) Detention incident to search Michigan v.
Summers ( 1981 ) Muehler v. Mena ( 2005 ) Bailey v. United States ( 2013 ) Detention during vehicle stop Pennsylvania v. Mimms ( 1977 ) Maryland v. Wilson (
1997 ) Rodriguez v. United States ( 2015 ) Excessive force Tennessee v. Garner ( 1985 ) Graham v. Connor ( 1989 ) Scott v. Harris ( 2007 ) Plumhoff v. Rickard (
2014 ) Remedies Exclusionary rule Origins Adams v. New York ( 1904 ) Weeks v. United States ( 1914 ) Silverthorne Lumber Co. v. United States ( 1920 )
Impeachment exception Agnello v. United States ( 1925 ) Walder v. United States ( 1954 ) United States v. Havens ( 1980 ) James v. Illinois ( 1990 ) Good -
faith exception United States v.
</item 2>

<item 3>
Mapp v. Ohio
Bustamonte ( 1973 ) United States v. Matlock ( 1974 ) Illinois v. Rodriguez ( 1990 ) Georgia v. Randolph ( 2006 ) Fernandez v. California ( 2014 ) Plain view
Coolidge v. New Hampshire ( 1971 ) Arizona v. Hicks ( 1987 ) Horton v. California ( 1990 ) Minnesota v. Dickerson ( 1993 ) Vehicle searches Carroll v. United
States ( 1925 ) Chambers v. Maroney ( 1970 ) Cardwell v. Lewis ( 1974 ) Arkansas v. Sanders ( 1979 ) United States v. Ross ( 1982 ) California v. Carney ( 1985
) Florida v. Jimeno ( 1991 ) California v. Acevedo ( 1991 ) Wyoming v. Houghton ( 1999 ) Florida v. White ( 1999 ) Collins v. Virginia ( 2018 ) Searches
incident to arrest Agnello v. United States ( 1925 ) Harris v. United States ( 1947 ) Trupiano v. United States ( 1948 ) United States v.
</item 3>

<item 4>
Mapp v. Ohio
United States ( 1948 ) United States v. Rabinowitz ( 1950 ) Chimel v. California ( 1969 ) United States v. Robinson ( 1973 ) United States v. Chadwick ( 1977 )
New York v. Belton ( 1981 ) Knowles v. Iowa ( 1998 ) Thornton v. United States ( 2004 ) Arizona v. Gant ( 2009 ) Riley v. California ( 2014 ) Breathalyzers ,
blood samples , DNA Schmerber v. California ( 1966 ) Cupp v. Murphy ( 1973 ) Missouri v. McNeely ( 2013 ) Maryland v. King ( 2013 ) Birchfield v. North Dakota (
2016 ) Protective sweeps Maryland v. Buie ( 1990 ) Inventory searches South Dakota v. Opperman ( 1976 ) Illinois v. Lafayette ( 1983 ) Border searches Almeida -
Sanchez v. United States ( 1973 ) United States v. Ortiz ( 1975 ) United States v. Martinez - Fuerte ( 1976 ) United States v. Ramsey ( 1977 ) United States v.
</item 4>

<item 5>
Mapp v. Ohio
Counselman v. Hitchcock ( 1892 ) Hale v. Henkel ( 1906 ) Terry v. Ohio ( 1968 ) United States v. Mendenhall ( 1980 ) Florida v. Royer ( 1983 ) United States v.
Jacobsen ( 1984 ) INS v. Delgado ( 1984 ) Michigan v. Chesternut ( 1988 ) Brower v. County of Inyo ( 1989 ) California v. Hodari D. ( 1991 ) Florida v. Bostick
( 1991 ) Soldal v. Cook County ( 1992 ) United States v. Drayton ( 2002 ) Brendlin v. California ( 2007 ) Fourth Amendment standing Jones v. United States (
1960 ) Rakas v. Illinois ( 1978 ) Minnesota v. Olson ( 1990 ) Minnesota v. Carter ( 1998 ) Byrd v. United States ( 2018 ) Probable Cause Dumbra v. United States
( 1925 ) Brinegar v. United States ( 1949 ) Draper v. United States ( 1959 ) Aguilar v.
</item 5>

<item 6>
Mapp v. Ohio
§ 1983 Monroe v. Pape ( 1961 ) Malley v. Briggs ( 1986 ) ( hide ) Incorporation against States Unreasonable search and seizure Wolf v. Colorado ( 1949 ) Rochin
v. California ( 1952 ) Irvine v. California ( 1954 ) Elkins v. United States ( 1960 ) Mapp v. Ohio ( 1961 ) Warrant requirements Ker v. California ( 1963 )
Aguilar v. Texas ( 1964 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Mapp_v._Ohio&oldid=819300745 '' Categories : United States Supreme Court
decisions that overrule a prior Supreme Court decision Cuyahoga County , Ohio United States Supreme Court cases United States Fourth Amendment case law 20th
century American trials 1961 in United States case law Incorporation case law American Civil Liberties Union litigation United States Supreme Court cases of the
Warren Court Cleveland Division of Police Hidden categories : Articles needing additional references from October 2017 All articles needing additional
references Talk Contents About Wikipedia Simple English Edit links This page was last edited on 8 January 2018 , at 16 : 31 .
</item 6>

<item 7>
Mapp v. Ohio
The Supreme Court accomplished this by use of a principle known as selective incorporation ; in Mapp this involved the incorporation of the provisions , as
interpreted by the Court , of the Fourth Amendment which are applicable only to actions of the federal government into the Fourteenth Amendment due process
clause which is applicable to actions of the states . Contents ( hide ) 1 Circumstances of the case 2 Decision 3 See also 4 References 5 Further reading 6
External links Circumstances of the case ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( October 2017 ) ( Learn how and when to remove this template message )
Dollree Mapp was an employee in the illegal gambling rackets dominated by Cleveland rackets kingpin Shon Birns .
</item 7>

<item 8>
Mapp v. Ohio
employees , and patients New Jersey v. T.L.O. ( 1985 ) O'Connor v. Ortega ( 1987 ) Skinner v. Railway Labor Executives Ass'n ( 1989 ) National Treasury
Employees Union v. Von Raab ( 1989 ) Vernonia School District 47J v. Acton ( 1995 ) Chandler v. Miller ( 1997 ) Ferguson v. City of Charleston ( 2001 ) Board of
Education v. Earls ( 2002 ) Safford Unified School District v. Redding ( 2009 ) City of Ontario v. Quon ( 2010 ) `` Special needs '' searches : Property of
probationers and parolees Griffin v. Wisconsin ( 1987 ) United States v. Knights ( 2001 ) Samson v. California ( 2006 ) Administrative inspections Frank v.
Maryland ( 1959 ) Camara v. Municipal Court ( 1967 ) See v. City of Seattle ( 1967 ) Marshall v. Barlow 's , Inc. ( 1978 ) Donovan v. Dewey ( 1980 ) New York v.
Burger ( 1983 ) Michigan v.
</item 8>

<item 9>
Mapp v. Ohio
ISBN 0 - 8204 - 7267 - 0 . External links ( edit ) Wikisource has original text related to this article : Mapp v. Ohio Archival source documents relating to the
Mapp case at Cleveland Memory Dollree Mapp , Who Defied Police Search in Landmark Case , Is Dead - New York Times `` Supreme Court Landmark Case Mapp v. Ohio ''
from C - SPAN 's Landmark Cases : 12 Historic Supreme Court Decisions ( hide ) United States 4th Amendment case law Scope of the Fourth Amendment What
constitutes a search ? Ex parte Jackson ( 1878 ) Boyd v. United States ( 1886 ) Gouled v. United States ( 1921 ) Burdeau v. McDowell ( 1921 ) Hester v. United
States ( 1924 ) United States v. Lee ( 1927 ) Olmstead v. United States ( 1928 ) Goldman v. United States ( 1942 ) On Lee v. United States ( 1952 ) Abel v.
United States ( 1960 ) Silverman v. United States ( 1961 ) Lewis v.
</item 9>

<item 10>
Mapp v. Ohio
Ciraolo ( 1986 ) Dow Chemical Co. v. United States ( 1986 ) United States v. Dunn ( 1987 ) California v. Greenwood ( 1988 ) Florida v. Riley ( 1989 ) Skinner v.
Railway Labor Executives Ass'n ( 1989 ) United States v. Verdugo - Urquidez ( 1990 ) United States v. Bond ( 2000 ) Kyllo v. United States ( 2001 ) Illinois v.
Caballes ( 2005 ) United States v. Jones ( 2012 ) Florida v. Jardines ( 2013 ) Klayman v. Obama ( 2013 ) ACLU v. Clapper ( 2013 ) What constitutes a seizure ?
</item 10>

<item 11>
Mapp v. Ohio
On May 23 , 1957 , police officers in Cleveland , Ohio , received an anonymous tip by phone that Virgil Ogletree , a numbers operator who was wanted for
questioning in the bombing of rival numbers racketeer and future boxing promoter Don King 's home three days earlier , might be found at Mapp 's house , as well
as illegal betting slips and equipment employed in the `` California Gold '' numbers operation set up by Mapp 's boyfriend Edward Keeling . Three officers went
to the home and asked for permission to enter , but Mapp , after consulting her lawyer by telephone , refused to admit them without a search warrant . Two
officers left , and one remained , watching the house from across the street . Thirteen hours later , four cars full of police arrived and knocked on the door .
When she did n't answer , they forced the door . Mapp asked to see the alleged warrant and was shown a piece of paper which she snatched away from an officer ,
putting it inside her dress . The officers struggled with Mapp and recovered the piece of paper which was not seen by her or her lawyers again , and was not
introduced as evidence in any of the ensuing court proceedings .
</item 11>

<item 12>
Mapp v. Ohio
23 , 1957 , p. 1 . Jump up ^ http://www.infoplease.com/us/supreme-court/cases/ar19.html Further reading ( edit ) Long , Carolyn ( 2006 ) . Mapp v. Ohio :
Guarding Against Unreasonable Searches and Seizures . University Press of Kansas . ISBN 0 - 7006 - 1441 - 9 . Stewart , Potter ( 1983 ) . `` The Road to Mapp v.
Ohio and beyond : The Origins , Development and Future of the Exclusionary Rule in Search - and - Seizure Cases '' . Columbia Law Review . 83 ( 6 ) : 1365 --
1404 . doi : 10.2307 / 1122492 . JSTOR 1122492 . Zotti , Priscilla H. Machado ( 2005 ) . Injustice for All : Mapp vs. Ohio and the Fourth Amendment . New York :
Peter Lang . ISBN 0 - 8204 - 7267 - 0 .
</item 12>

<item 13>
Mapp v. Ohio
Ohio Supreme Court reversed . Court membership Chief Justice Earl Warren Associate Justices Hugo Black Felix Frankfurter William O. Douglas Tom C. Clark John M.
Harlan II William J. Brennan , Jr . Charles E. Whittaker Potter Stewart Case opinions Majority Clark , joined by Warren , Black , Douglas , Brennan Concurrence
Black Concurrence Douglas Concurrence Stewart Dissent Harlan , joined by Frankfurter , Whittaker Laws applied U.S. Const . amends. IV , XIV This case overturned
a previous ruling or rulings Wolf v. Colorado ( 1949 ) Mapp v. Ohio , 367 U.S. 643 ( 1961 ) , was a landmark case in criminal procedure , in which the United
States Supreme Court decided that evidence obtained in violation of the Fourth Amendment , which protects against `` unreasonable searches and seizures , '' may
not be used in state law criminal prosecutions in state courts , as well as in federal criminal law prosecutions in federal courts as had previously been the
law .
</item 13>

<item 14>
Mapp v. Ohio
Ramsey ( 1977 ) United States v. Montoya De Hernandez ( 1985 ) United States v. Flores - Montano ( 2004 ) `` Special needs '' searches : Checkpoints Michigan
Department of State Police v. Sitz ( 1990 ) City of Indianapolis v. Edmond ( 2000 ) Illinois v. Lidster ( 2004 ) `` Special needs '' searches : Students ,
employees , and patients New Jersey v. T.L.O.
</item 14>

<item 15>
Mapp v. Ohio
United States ( 1961 ) Lewis v. United States ( 1966 ) Hoffa v. United States ( 1966 ) Katz v. United States ( 1967 ) Terry v. Ohio ( 1968 ) United States v.
White ( 1971 ) California Bankers Association v. Schultz ( 1974 ) Smith v. Maryland ( 1979 ) Walter v. United States ( 1980 ) United States v. Knotts ( 1983 )
United States v. Place ( 1983 ) Illinois v. Andreas ( 1983 ) United States v. Jacobsen ( 1984 ) Oliver v. United States ( 1984 ) United States v. Karo ( 1984 )
California v. Ciraolo ( 1986 ) Dow Chemical Co.
</item 15>

<item 16>
Mapp v. Ohio
Mapp was arrested , charged , and cleared on a misdemeanor charge of possessing numbers paraphernalia ; but several months later , after she refused to testify
against Shon Birns , Edward Keeling and their associates at their trial that October for the attempted shakedown of Don King , she was prosecuted for possession
of the books , found guilty at a 1958 trial of `` knowingly having had in her possession and under her control certain lewd and lascivious books , pictures ,
and photographs in violation of 2905.34 of Ohio 's Revised Code '' , and sentenced to one to seven years in prison . Mapp then appealed her case to the Supreme
Court , on the grounds that the police had no probable cause to suspect her of having the books . She stated that the 4th Amendment should be incorporated to
the state and local level . She argued that the police could n't use the books as evidence in trial because they were found without a warrant and therefore
illegally recovered . Mapp is the first to call upon this law . Decision ( edit ) The U.S. Supreme Court voted 5 - 3 in favor of Mapp .
</item 16>

<item 17>
Mapp v. Ohio
Supreme Court voted 5 - 3 in favor of Mapp . The Court overturned the conviction , and five justices found that the States were bound to exclude evidence seized
in violation of the 4th Amendment . This ruling officially applied the exclusionary rule to the states . See also ( edit ) United States Bill of Rights Fruit of
the poisonous tree Exclusionary rule References ( edit ) Jump up ^ Zotti , Priscilla . Injustice for All ( Peter Lang , 2005 ) . Jump up ^ Mapp v. Ohio , 367
U.S. 643 ( U.S. 1961 ) . Jump up ^ Duignan , Brian ( 2012 - 05 - 25 ) . `` Mapp v. Ohio '' . Encyclopædia Britannica Online . Encyclopædia Britannica Inc .
Retrieved March 19 , 2014 . Jump up ^ https://www.law.cornell.edu/supremecourt/text/367/643#writing - Jump up ^ Williams , Bob . `` Dolly Mapp Sheds Glamour Gal
Role '' , Cleveland Call and Post , Nov.
</item 17>

<item 18>
Mapp v. Ohio
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Mapp v. Ohio
When asked about the warrant during oral argument at the Supreme Court , the Cleveland prosecutor arguing the case cautiously deflected the question , which the
court did not press . As the search of Mapp 's second - floor , 2 - bedroom apartment began , police handcuffed her for being belligerent . The police searched
the house thoroughly , and discovered Ogletree , who was subsequently cleared on the bombing charge , hiding in the apartment of the downstairs tenant , Minerva
Tate . In the search of Mapp 's apartment and in a footlocker in the basement of the house police found a quantity of `` California Gold '' betting slips and
paraphernalia . They also found a pistol and a small quantity of pornographic books and pictures which Mapp stated a previous tenant named Morris Jones had left
behind .
</item 19>

<item 20>
Mapp v. Ohio
Mapp v. Ohio - wikipedia Mapp v. Ohio Jump to : navigation , search Mapp v. Ohio Supreme Court of the United States Argued March 29 , 1961 Decided June 19 ,
1961 Full case name Dollree Mapp v. State of Ohio Citations 367 U.S. 643 ( more ) 81 S. Ct. 1684 ; 6 L. Ed . 2d 1081 ; 1961 U.S. LEXIS 812 ; 86 Ohio L. Abs. 513
; 16 Ohio Op . 2d 384 ; 84 A.L.R. 2d 933 Prior history Defendant convicted , Cuyahoga County , Ohio Court of Common Pleas ; affirmed , Ohio Court of Appeals ;
affirmed , Ohio Supreme Court 166 N.E. 2d 387 ( Ohio 1960 ) Subsequent history Rehearing denied , 368 U.S. 871 ( 1961 ) Holding The Fourth Amendment prohibition
against unreasonable searches and seizures , as applied to the states through the Fourteenth , excludes unconstitutionally obtained evidence from use in
criminal prosecutions . Ohio Supreme Court reversed .
</item 20>
=== END ITEM id=5c3cb78d630c7f14 ===

=== ITEM id=ad90f7cc28a9f300 ===
Gold sentences and facts:
Sentence 0: The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran on Monday, February 8, 1993, killing all 133 people on board both aircraft involved—an Iran Air Tours Tupolev Tu-154M, registered EP-ITD, and an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
  Fact 0.0: The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran.
  Fact 0.1: The collision occurred on Monday, February 8, 1993.
  Fact 0.2: The collision killed all 133 people on board both aircraft involved.
  Fact 0.3: One aircraft involved was an Iran Air Tours Tupolev Tu-154M, registered EP-ITD.
  Fact 0.4: The other aircraft involved was an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
Sentence 1: Iran Air Tours is an airline based in Tehran, Iran.
  Fact 1.0: Iran Air Tours is an airline.
  Fact 1.1: Iran Air Tours is based in Tehran, Iran.

Retrieved items:
<item 1>
Charkhi Dadri mid-air collision
The Charkhi Dadri mid-air collision occurred on 12 November 1996 over the village of Charkhi Dadri, to the west of New Delhi, India.

 The aircraft involved were a Saudi Arabian Airlines Boeing 747-100B en route from Delhi to Dhahran, Saudi Arabia, and a Kazakhstan Airlines Ilyushin Il-76 en
route from Chimkent, Kazakhstan, to Delhi.

 The crash killed all 349 people on board both planes, making it the world's deadliest mid-air collision, the deadliest aviation accident to occur in India, and
the third-deadliest aircraft accident in the history of aviation, behind only the Tenerife airport disaster and Japan Airlines Flight 123.
</item 1>

<item 2>
Azerbaijanis
Azerbaijanis ( ) or Azeris (Azerbaijani: "Azərbaycanlılar" آذربایجانلیلار, "Azərilər" آذریلر), also known as Azerbaijani Turks (Azerbaijani: "Azərbaycan
türkləri" آذربایجان تورکلری), are a Turkic ethnic group living mainly in Iranian Azerbaijan and the independent Republic of Azerbaijan.

 They are the second-most numerous ethnic group among the Turkic peoples after Anatolian Turks.

 They are predominantly Shi'i Muslims, and have a mixed cultural heritage, including Turkic, Iranian, and Caucasian elements.

 They comprise the largest ethnic group in Republic of Azerbaijan and by far the second-largest ethnic group in neighboring Iran.

 The world's largest number of ethnic Azerbaijanis live in Iran, followed by Azerbaijan.
</item 2>

<item 3>
1955 Cincinnati mid-air collision
The 1955 Cincinnati mid-air collision occurred on January 12, 1955, when a Trans World Airlines Martin 2-0-2 on takeoff from Boone County Airport (now the
Cincinnati/Northern Kentucky International Airport) collided in mid-air with a privately owned Douglas DC-3 that had entered the airport's control space without
proper clearance.

 There were no survivors.
</item 3>

<item 4>
US Airways Flight 1549
US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of
Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.

 Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.

 All 155 people aboard were rescued by nearby boats and there were few serious injuries.
</item 4>

<item 5>
1963 Aeroflot Tupolev Tu-124 Neva river ditching
The 1963 Aeroflot Tupolev Tu-124 Neva river ditching was a water landing by a Tupolev Tu-124 of the Soviet state airline "Aeroflot" (Moscow division).

 The aircraft took off from Tallinn-Ülemiste Airport (TLL) at 08:55 on 21 August with 45 passengers and 7 crew on board.

 The aircraft (registration number SSSR-45021) was built in 1962 and was scheduled to fly to Moscow–Vnukovo (VKO) under the command of 27-year-old captain
Victor Mostovoy.

 After takeoff the nose gear did not retract.

 Ground control diverted the flight to Leningrad (LED) – because of fog at Tallinn.
</item 5>

<item 6>
1948 Northwood mid-air collision
The 1948 Northwood mid-air collision took place on 4 July at 15:03 when a Douglas DC-6 of Scandinavian Airlines System (SAS) and an Avro York C.1 of the Royal
Air Force (RAF) collided in mid-air over Northwood in London, UK.

 All thirty-nine people aboard both aircraft were killed.

 It was SAS's first fatal aviation accident and was at the time the deadliest civilian aviation accident in the UK.

 It is still the deadliest mid-air collision in British history.
</item 6>

<item 7>
Ta'if Regional Airport
Ta'if Regional Airport (IATA: TIF, ICAO: OETF) is an airport in Ta'if, Saudi Arabia.

 Despite its name, it also offers many international flights as well.

 The airport is located 30 km to the east of Taif and 70 km from Mecca.

 The airport is considered important in Saudi aviation history as it witnessed the first landing of Ibn Saud's plane, founder of the Kingdom.

 It was converted to a regional airport in 2009 when GACA allowed international airlines to operate at the airport as the city's population was increasing and
to reduce pressure on the three main airports at the time.

 Despite being named as a "Regional" airport, the airport actually has international flights destinations in half a dozen countries outside of Saudi Arabia.
</item 7>

<item 8>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 8>

<item 9>
1993 Tehran mid-air collision
The 1993 Tehran mid-air collision occurred just outside the Iranian capital city of Tehran on Monday, February 8, 1993, killing all 133 people on board both
aircraft involved—an Iran Air Tours Tupolev Tu-154M, registered EP-ITD, and an Islamic Republic of Iran Air Force (IRIAF) Sukhoi Su-24 attack aircraft.
</item 9>

<item 10>
Bukovyna Airlines
Bukovyna Airlines, also known as Bukovyna Aviation Enterprise, is a charter airline based in Chernivtsi, Ukraine, operating chartered passenger flights out of
Chernivtsi International Airport.

 The company was founded in 1999.

 In 2013 Bukovyna was one of two Ukrainian airlines that had sanctions imposed against them by the US government.

 Bukovyna Airlines was hit with sanctions because it was leasing its US-built McDonnell Douglas MD-80 series aircraft to Iranian airlines Mahan Air and Iran
Air.

 The Iranian airlines were themselves under sanction by the US government.
</item 10>

<item 11>
Shaykh Muhammad ibn Thaleb
Muhammad ibn Thalib ibn Abd Allah ibn Ni`mat Allah ibn Sadr ad-Din ibn Shaykh Baha' ad-Din ash-Shirazi (Arabic: محمد ابن طالب عبدالله ابن نعمات الله ابن صدر
الدين ابن شيخ بهاءالدين الشيرازي‎ ‎ ) was a 15th-century Persian physician from Shiraz, Iran.
</item 11>

<item 12>
United Airlines Flight 736
United Airlines Flight 736 was a daily U.S. transcontinental passenger flight operated by United Airlines that crashed on April21, 1958, following a mid-air
collision.

 The aircraft assigned to Flight 736, a Douglas DC-7 airliner carrying 47 persons, was flying at cruise altitude above Clark County, Nevada, en route to a
stopover at Denver, Colorado, when it was struck by a United States Air Force fighter jet crewed by two pilots.

 The collision occurred at 8:30 a.m. in clear weather within a major commercial airway; both aircraft fell out of control from 21000 ft and crashed into
unpopulated desert terrain southwest of Las Vegas, Nevada.
</item 12>

<item 13>
1993 Auckland mid-air collision
The 1993 Auckland mid-air collision was an aircraft accident in New Zealand.

 It occurred on 26 November 1993, when two aircraft operated by Airwork, under contract to the New Zealand Police, collided and crashed in central Auckland.

 The mid-air collision of the Aérospatiale TwinStar helicopter and Piper Archer aeroplane resulted in the deaths of all four occupants – a civilian Airwork
pilot on each aircraft and two New Zealand Police officers on the helicopter.

 The accident occurred in daylight with excellent visibility, in uncontrolled airspace (class G), with both aircraft flying under visual flight rules.

 Both the helicopter and aeroplane were operated by Airwork (NZ), and working under contract to the New Zealand Police at the time of the accident.
</item 13>

<item 14>
1965 Carmel mid-air collision
The 1965 Carmel mid-air collision occurred on December 4, 1965, when Eastern Air Lines Flight 853 (N6218C), a Lockheed Super Constellation en route from Boston
Logan International Airport to Newark International Airport, collided in mid-air with Trans World Airlines Flight 42 (N748TW), a Boeing 707-131B en route from
San Francisco International Airport to John F. Kennedy International Airport, over Carmel, New York, United States.
</item 14>

<item 15>
Iran Air Tours
Iran Air Tours is an airline based in Tehran, Iran.

 The airline mainly operates under the English name Iran Airtour (i.e. without the plural "s") as written in Persian (Persian: ایران ایر تور‎ ‎ ).

 This error is due to confusion between different pluralization rules in English and Persian.

 Iran Air Tours was established as a subsidiary of Iran Air and operates scheduled domestic services and international services in the Middle East as well as
Eastern Europe, as well as charter services.
</item 15>

<item 16>
Stepanakert Airport
Stepanakert Airport (Armenian: Ստեփանակերտի Օդանավակայան ), is an airport in Khojaly, near Stepanakert, the capital city of the "de facto" independent Republic
of Artsakh (NKR) which is an internationally recognized part of Azerbaijan.

 The airport has been under the control of the Republic of Artsakh since 1992.

 Flights ceased to take place with the escalation of the Nagorno-Karabakh War in 1990.

 As the airport lies within the internationally recognized borders of Azerbaijan, and the current government is unrecognized, there are no codes for the airport
in the official IATA list.
</item 16>

<item 17>
Baghdad Airport Road
The Baghdad Airport Road is a 12-kilometer (7.5 mi) stretch of highway in Baghdad, Iraq linking the Green Zone, a heavily fortified area at the center of
Baghdad, to Baghdad International Airport (BIAP).

 It also links different parts of Baghdad to the Airport and connects neighboring areas to each other.

 It became prominent after the 2003 invasion of Iraq following its capture by the Coalition Forces.

 Although it was commonly referred to by the military Main Supply Route (MSR) designation "Route Irish", the route from the International Zone to the airport
stretches over two MSRs: Route Aeros, the section leading into and out of the International Zone, and Route Irish, which stretches east from the airport, then
turns south (past the junction with Route Aeros) to a junction with Highway 1 (MSR Tampa).
</item 17>

<item 18>
Adel Ferdosipour
Adel Ferdosipour (Persian:عادل فردوسی پور ; born 2 October 1974), is an Iranian journalist, translator,university teacher, football commentator and television
show host and producer.

 He is the host and producer of the popular TV show "Navad" ("ninety" in Persian language, referencing the standard duration of an association football match).

 The TV show "Navad" has been on air for 19 years now.

 His parents are from Rafsanjan, a city in Kerman Province.

 He is an alumnus of Sharif University of Technology and PHD student of media management at University of Tehran and also a lecturer of professional language.

 Adel is a close friend of Ali Daei as they both attended the same university.

 He is a member and the captain of celebrities team in Iran.
</item 18>

<item 19>
Inter Island Airways
Inter Island Airways (also known as "Inter Island Air") is a South Pacific regional airline based in Pago Pago, American Samoa.

 Inter Island Airways operates passenger and cargo flights in and between American Samoa, Independent Samoa and to neighboring Pacific island countries.

 Its main base of operations is at Pago Pago International Airport.
</item 19>

<item 20>
Traffic collision avoidance system
A traffic collision avoidance system or traffic alert and collision avoidance system (both abbreviated as TCAS, and pronounced tee-kas) is an aircraft collision
avoidance system designed to reduce the incidence of mid-air collisions between aircraft.

 It monitors the airspace around an aircraft for other aircraft equipped with a corresponding active transponder, independent of air traffic control, and warns
pilots of the presence of other transponder-equipped aircraft which may present a threat of mid-air collision (MAC).

 It is a type of airborne collision avoidance system mandated by the International Civil Aviation Organization to be fitted to all aircraft with a maximum
take-off mass (MTOM) of over 5700 kg or authorized to carry more than 19 passengers.

 CFR 14, Ch I, part 135 requires that TCAS I is installed for aircraft with 10-30 passengers and TCAS II for aircraft with more than 30 passengers.
</item 20>
=== END ITEM id=ad90f7cc28a9f300 ===
