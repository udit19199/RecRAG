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

=== ITEM id=a51e131081dcf9b2 ===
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
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 1>

<item 2>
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
</item 2>

<item 3>
North Creek Railroad Station
The North Creek Railroad Station is a historic railroad station complex located at North Creek, Warren County, New York.

 The complex consists of the railroad station, the freight house, round house, turntable, and horse barn.

 The station was built in 1874 and is a simple, rectangular, gable roofed building with a broad, overhanging strut-supported roof in the Stick-Eastlake style.

 Its exterior is covered with vertical boards.
</item 3>

<item 4>
Floral Park, New York
Floral Park is an incorporated village in Nassau County, New York, United States, on Long Island.

 The neighborhood of Floral Park in the New York City borough of Queens, is adjacent to the village.

 The village is at the western border of Nassau County, and is located mainly in the Town of Hempstead, while the section north of Jericho Turnpike is within
the Town of North Hempstead.

 The population as of the US Census of 2010 is 15,863.
</item 4>

<item 5>
Jamestown Gateway Train Station
The Jamestown Gateway Train Station, also known as the Jamestown Erie Railroad station, and the Erie-Lackawanna Railroad Station, is a historic train station
located at Jamestown in Chautauqua County, New York.

 Although no longer an active railroad station due to a lack of passenger service in the area after a restoration done in 2011 the building currently serves as
a bus transportation center and community space for Jamestown.

 The first train arrived at Jamestown on August 25, 1860 as part of the Atlantic and Great Western Railroad.
</item 5>

<item 6>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 6>

<item 7>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 7>

<item 8>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 8>

<item 9>
Ronkonkoma (LIRR station)
Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.

 The station is the eastern terminus of the Ronkonkoma Branch and the western terminus of the out Branch.
</item 9>

<item 10>
Cambridge Springs (Erie Railroad station)
Cambridge Springs (formerly Cambridge) was a railroad station for the Erie Railroad in Cambridge Springs, Crawford County, Pennsylvania, United States.

 Cambridge Springs station was on the Main Line's Meadville Division, which was the section of the line between Salamanca, New York and Meadville, Pennsylvania.

 The station was located 501.2 mi from Manhattan and the Barclay Street Ferry, which connected to Pavonia Terminal in Jersey City, New Jersey and 480.8 mi from
Hoboken Terminal in Hoboken, New Jersey.

 For nearly three decades, the station had connections to the Northwestern Pennsylvania Railway, which was a trolley line that connected the city of Erie and
Meadville.

 Modern Erie Railroad station signage denoted the station as "Home of Alliance College," a local private university that closed in 1987.
</item 10>

<item 11>
Ronkonkoma, New York
Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.

 The population of the CDP was 19,082 at the 2010 census.
</item 11>

<item 12>
Rynella, Louisiana
Rynella is an unincorporated community in Iberia Parish, Louisiana, that consists of a few residential dwellings and a volunteer fire department along Highway
329 (also known as the Avery Island Highway).

 The name "Rynella" allegedly is an acronym deriving from the last two letters of the first names of three local women, Rosema"RY", Pauli"NE", and Lei"LA"
McIlhenny (someone eventually adding an extra L to the resulting word).

 They were daughters of Edward Avery McIlhenny, a noted Louisiana conservationist who presided over McIlhenny Company, maker of Tabasco brand pepper sauce at
nearby Avery Island.

 (At one time McIlhenny operated a general store at Rynella and he owned much of the land that now comprises and surrounds the community.)
</item 12>

<item 13>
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
</item 13>

<item 14>
Anton Media Group
Anton Media Group, formerly Anton Community Newspapers, and also known by its legal name Long Island Community Newspapers, Inc. is a print media company based
in Mineola, NY on Long Island in Nassau County and produces 17 weekly newspapers in Nassau County as well as "Long Island Weekly" and special sections such as
Healthy Living, Camp & School, and Dining Guides.

 Anton Community Newspapers is one of the largest privately owned newspaper companies in New York State.
</item 14>

<item 15>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 15>

<item 16>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 16>

<item 17>
Lacona Railroad Station and Depot
Lacona Railroad Station and Depot, also known as New York Central and Hudson River Railroad Station and Depot, is a historic railway depot located at Lacona in
Oswego County, New York.

 It was built in 1891 by the New York Central and Hudson River Railroad.

 It is a small rectangular, one story, gable ended structure.
</item 17>

<item 18>
Long Island Electric Railway
The Long Island Electric Railway was a streetcar company operating in Brooklyn, Queens, and Nassau County, New York, United States between 1894 and 1926.

 The company was partially owned by the Long Island Consolidated Electric Companies, a holding company for the Long Island Rail Road and partially by August
Belmont and the Interborough Rapid Transit Company.

 It connected the east end of the Fulton Street El at Crescent Street station in City Line, Brooklyn with Jamaica, Queens, and ran from there to the Nassau
County line at Queens Village and to Far Rockaway, Queens via Nassau County.

 It also had a connection to Belmont Park.

 The New York and Long Island Traction Company used trackage rights over its line from Crescent Street to Queens Village.
</item 18>

<item 19>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 19>

<item 20>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 20>
=== END ITEM id=a51e131081dcf9b2 ===

=== ITEM id=547625b9c4f032e0 ===
Gold sentences and facts:
Sentence 0: The Wire Fox Terrier is a breed of dog, one of many terrier breeds.
  Fact 0.0: The Wire Fox Terrier is a breed of dog.
  Fact 0.1: The Wire Fox Terrier is one of many terrier breeds.
Sentence 1: The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.
  Fact 1.0: The West Siberian Laika, also called WSL, is a breed of hunting dog.
  Fact 1.1: The West Siberian Laika, also called WSL, is a breed of spitz type.

Retrieved items:
<item 1>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 1>

<item 2>
Signal Circuit of Halleston, a Wire Fox Terrier, won the 1926 Westminster show, its 50th, marking the fourth Fox Terrier Best in Show victory. Notes cover Fox
Terrier varieties and related terriers; Teddy Roosevelt Terriers; Swiss Appenzeller cheese, Sennenhunde and chicken varieties; and Australia’s native forests.
They also describe French scenthounds and pointing dogs, Gascony wine, Bulldogs, West Siberian Laikas, Mediterranean h
</item 2>

<item 3>
A wide-ranging reference collection spans animals, food, forests, film, television, animation, games, music, theatre, and literature. It notes Wire Fox Terrier
Signal Circuit of Halleston’s 1926 Westminster win, the show’s 50th, and the breed’s fourth Best in Show; covers terriers, hounds, dogs, cheese, and wine; and
profiles many works and creators, from Batman, Superman, Disney, Pixar, and *Adventure Time* to classic films
</item 3>

<item 4>
Teddy Roosevelt Terrier
The Teddy Roosevelt Terrier is a small to medium-sized American hunting terrier.

 Lower-set with shorter legs, more muscular, and heavier bone density than its cousin the American Rat Terrier.

 There is much diversity in the history of the Teddy Roosevelt Terrier breed and it shares a common early history with the American Rat Terrier, Fox Paulistinha
and Tenterfield Terrier.

 It is said the Rat Terrier background stems from the terriers or other dogs that were brought over by early English and other working class immigrants.

 Since the breed was a farm, hunting and utility dog there was little to no planned breeding other than breeding dogs with agreeable traits to each other in
order to produce the desired work ethic in the dog.

 It is assumed that the Feist (dog), Bull Terrier, Smooth Fox Terrier, Manchester Terrier, Whippet, Italian Greyhound, the now extinct English White Terrier,
Turnspit dog and or Wry Legged Terrier all share in the Teddy Roosevelt Terrier's ancestry.

 These early Ratting Terriers were then most likely bred to the Beagle or Beagle cross bred dogs (for increased scenting ability) and other dogs.
</item 4>

<item 5>
American Eskimo: German Spitz-derived companion/watchdog, renamed amid WWI prejudice; popular U.S. circus performer. English Springer: affectionate gun dog for
flushing/retrieving, also sniffer; recognized 1902, with show/working lines. German Spitz Klein: small German Spitz-type toy/utility dog. Picardy Spaniel: older
French hunting spaniel, weatherproof; now less popular, prone to ear infections. Welsh Springer: red-and-white hunting dog, loyal
</item 5>

<item 6>
Pomeranian (dog)
The Pomeranian (often known as a Pom or Pom Pom) is a breed of dog of the Spitz type that is named for the Pomerania region in Germany and Poland in Central
Europe.

 Classed as a toy dog breed because of its small size, the Pomeranian is descended from the larger Spitz type dogs, specifically the German Spitz.

 It has been determined by the Fédération Cynologique Internationale to be part of the German Spitz breed; and in many countries, they are known as the
Zwergspitz ("Dwarf-Spitz").
</item 6>

<item 7>
Braque Francais
The Braques français are hunting dogs, from a very old type of gun dog used for pointing the location of game birds for a hunter.

 There are two breeds of Braque français, both from the south of France, the Braque français, type Gascogne (French Pointing Dog - Gascogne type, larger size)
and the Braque français, type Pyrénées (French Pointing Dog - Pyrenean type, smaller size) They are popular hunting dogs in France, but are seldom seen
elsewhere.
</item 7>

<item 8>
Cretan Hound
The Kritikos Lagonikos (Cretan Hound) (Greek:Kρητικός Λαγωνικός) is a hunting breed of dog from the island of Crete, in Greece.

 It is considered
</item 8>

<item 9>
Fox Terrier
Fox Terriers are two different breeds of the terrier dog type: the Smooth Fox Terrier and the Wire Fox Terrier.

 Both of these breeds originated in the 19th century from a handful of dogs who are descended from earlier varieties of British terriers, and are related to
other modern white terrier breeds.

 In addition, a number of breeds have diverged from these two main types of fox terrier and have been recognised separately, including the Jack Russell Terrier,
Miniature Fox Terrier and Rat Terrier.

 The Wire and Smooth Fox Terriers share similar characteristics, the main differences being in the coat and markings.

 They have been successful in conformation shows, more prominently in America than their homeland.
</item 9>

<item 10>
German Spitz (Klein)
The German Spitz Klein is a breed of dog of the German Spitz type.

 They are usually classed as a toy or utility breed.
</item 10>

<item 11>
Signal Circuit of Halleston, a Wire Fox Terrier, won the 1926 Westminster show—the event’s 50th and the fourth Fox Terrier Best in Show winner. Fox Terriers
comprise Smooth and Wire breeds, developed in 19th-century Britain; related breeds include the Jack Russell, Miniature Fox and Rat Terriers. Teddy Roosevelt
Terriers, descended from working terriers and other breeds, are intelligent, alert hunting companions. Caesar, King Edward VII’s Wire Fox Terrier
</item 11>

<item 12>
The Bulldog is a muscular, wrinkled English breed, ranked fourth among US purebreds in 2007. West Siberian Laikas are versatile barking hunting dogs whose
formal breeding resumed in 1946. Mediterranean warren hounds, including Cretan and Canary Island hounds, typically hunt using smell, sight, and hearing. Segugio
Italiano has short- and wire-haired varieties. Guatemala’s national Dogo is locally recognized; Cuba’s Bull Mastiff-type Dog
</item 12>

<item 13>
Chien Français Blanc et Noir
The Chien Français Blanc et Noir (FCI No.220) translated into English as the French White and Black Hound, is a breed of dog of the scenthound type, originating
in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 13>

<item 14>
Wire Fox Terrier
The Wire Fox Terrier is a breed of dog, one of many terrier breeds.

 It is a fox terrier, and although it bears a resemblance to the smooth fox terrier, they are believed to have been developed separately.
</item 14>

<item 15>
West Siberian Laika
The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.

 Russian publications indicate that the term West Siberian Laika loosely applied to hunting dogs originating with the Mansi and Khanty people in Ural and West
Siberia, but there were no standards or registrations of WSL as such until 1930.

 Then WWll disrupted it for a while, but "systematic breeding with registrations" resumed after the war ended, in 1946.

 This was the time the breed began taking modern shape.

 Before that hunters only knew of Mansi Laika and Khanty Laika.

 In early 1960 many hunters in Ural still preferred the term Mansi Laika, when speaking of West Siberian Laika.

 In Russian language, the term Laika originated from the word "layat" that means to bark.

 The word Laika simply means "barker".

 Any hunting Laika is a bark pointer (pointing at animal of interest by barking and staying with the animal ).

 It is a versatile dog depending on use and environment, but in certain parts of the country they have become more specialized.
</item 15>

<item 16>
Teddy Roosevelt Terrier
Maximizing the influences from these various breeds provides the modern Teddy Roosevelt Terrier with a keen sense of awareness and prey drive, an acute sense of
smell and a very high intellect.

 Although they tend to be aloof with strangers they are devoted companion dogs with a strong desire to please and be near their owners side at all times.
</item 16>

<item 17>
Signal Circuit of Halleston
Signal Circuit of Halleston was a Wire Fox Terrier and winner of the 1926 Westminster Kennel Club Dog Show.

 This was the 50th Westminster show, and the fourth Fox Terrier to win best in show.
</item 17>

<item 18>
Welsh Springer Spaniel
The Welsh Springer Spaniel is a breed of dog and a member of the spaniel family.

 Thought to be comparable to the old Land Spaniel, they are similar to the English Springer Spaniel and historically have been referred to as both the Welsh
Spaniel and the Welsh Cocker Spaniel.

 They were relatively unknown until a succession of victories in dog trials by the breed increased its popularity.

 Following recognition by The Kennel Club in 1902, the breed gained the modern name of Welsh Springer Spaniel.

 The breed's coat only comes in a single colour combination of white with red markings, usually in a piebald pattern.

 Loyal and affectionate, they can become very attached to family members and are wary of strangers.

 Health conditions are limited to those common among many breeds of dog, although they are affected more than average by hip dysplasia and some eye conditions.

 They are a working dog, bred for hunting, and while not as rare as some varieties of spaniel, they are rarer than the more widely known English Springer
Spaniel with which they are sometimes confused.
</item 18>

<item 19>
Old Jock
Old Jock (1859–1871), was a Fox Terrier famous during the late 19th and early 20th centuries.

 A mostly white dog, he ran briefly with a hunting kennel before becoming a show dog, most notably with a victory at the show which popularised the Fox Terrier.

 His main show rivalry was with a dog named Tartar, and along with a dog named Trap, the three were popular sires of the Fox Terrier breed.

 He was also involved in the early formation of the Jack Russell Terrier and the Dandie Dinmont Terrier breeds.
</item 19>

<item 20>
The entries cover French hounds and regional wines. Gascony scenthounds—including Griffon, Petit and Grand Bleu, Basset Bleu, Ariegeois, and French and
Anglo-French breeds—are chiefly pack hunters; the Ariegeois is sociable, while “Petit” refers to small-game use, not size. Braque Français are southern French
pointing dogs in larger Gascogne and smaller Pyrénées types. Côtes de Gascogne is a
</item 20>
=== END ITEM id=547625b9c4f032e0 ===

=== ITEM id=37d7e3309dc5e1b4 ===
Gold sentences and facts:
Sentence 0: Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow Never Dies ( 1997 ) .
  Fact 0.0: Geoffrey Dyson Palmer, OBE, was born on 4 June 1927.
  Fact 0.1: Geoffrey Dyson Palmer holds the OBE honour.
  Fact 0.2: Geoffrey Dyson Palmer is an English actor.
  Fact 0.3: Geoffrey Dyson Palmer is known for his roles in British television sitcoms.
  Fact 0.4: Geoffrey Dyson Palmer played Jimmy Anderson in The Fall and Rise of Reginald Perrin, which aired from 1976 to 1979.
  Fact 0.5: Geoffrey Dyson Palmer played Ben Parkinson in Butterflies, which aired from 1978 to 1983.
  Fact 0.6: Geoffrey Dyson Palmer played Lionel Hardcastle in As Time Goes By, which aired from 1992 to 2005.
  Fact 0.7: Geoffrey Dyson Palmer's film appearances include A Fish Called Wanda (1988).
  Fact 0.8: Geoffrey Dyson Palmer's film appearances include The Madness of King George (1994).
  Fact 0.9: Geoffrey Dyson Palmer's film appearances include Mrs. Brown (1997).
  Fact 0.10: Geoffrey Dyson Palmer's film appearances include Tomorrow Never Dies (1997).

Retrieved items:
<item 1>
Geoffrey Palmer (actor)
as Lord Scarman The Long Walk to Finchley ( 2008 ) ; as John Crowder Agatha Christie 's Poirot : `` The Clocks '' ( 2009 ) as Vice Admiral Hamling Grandpa in My
Pocket `` Captain Dumbletwit 's Toughest Mission Yet ! '' ( 2010 ) as Grandad Gillbert Rev `` Christmas Special '' Series 2 , episode 7 ( 2011 ) as Martin Henry
IV , Part II ( 2012 ) ; as Lord Chief Justice Royal Variety Performance ( 2014 ) ; as the announcer ( voice - only ) Film ( edit ) A Prize of Arms ( 1962 ) as
Cpl . Myers Incident at Midnight ( 1963 ) as Dr. Tanfield Ring of Spies ( 1964 ) as Police Officer ( uncredited ) Cast a Giant Shadow ( 1966 ) as David (
uncredited ) O Lucky Man !
</item 1>

<item 2>
Wolf Hall (miniseries)
) Wolf Hall ( 2016 ) Happy Valley ( 2017 ) Golden Globe Award for Best Miniseries or Television Film The Snow Goose : A Story of Dunkirk ( 1971 ) That Certain
Summer ( 1972 ) The Shadow Box ( 1980 ) Bill ( 1981 ) Brideshead Revisited ( 1982 ) The Thorn Birds ( 1983 ) Something About Amelia ( 1984 ) The Jewel in the
Crown ( 1985 ) Promise ( 1986 ) Escape from Sobibor ( 1987 ) War and Remembrance ( 1988 ) Lonesome Dove ( 1989 ) Decoration Day ( 1990 ) One Against the Wind (
1991 ) Sinatra ( 1992 ) Barbarians at the Gate ( 1993 ) The Burning Season ( 1994 ) Indictment : The McMartin Trial ( 1995 ) Rasputin : Dark Servant of Destiny
( 1996 ) George Wallace ( 1997 ) From the Earth to the Moon ( 1998 ) RKO 281 ( 1999 ) Dirty Pictures ( 2000 ) Band of Brothers ( 2001 ) The Gathering Storm (
</item 2>

<item 3>
Robbie Coltrane
( 1975 ) John Hurt ( 1976 ) Derek Jacobi ( 1977 ) Peter Barkworth ( 1978 ) Edward Fox ( 1979 ) Alec Guinness ( 1980 ) Denholm Elliott ( 1981 ) Anthony Andrews (
1982 ) Alec Guinness ( 1983 ) Alan Bates ( 1984 ) Tim Pigott - Smith ( 1985 ) Bob Peck ( 1986 ) Michael Gambon ( 1987 ) David Jason ( 1988 ) Ray McAnally ( 1989
) John Thaw ( 1990 ) Ian Richardson ( 1991 ) Robert Lindsay ( 1992 ) John Thaw ( 1993 ) Robbie Coltrane ( 1994 ) Robbie Coltrane ( 1995 ) Robbie Coltrane ( 1996
) Nigel Hawthorne ( 1997 ) Simon Russell Beale ( 1998 ) Tom Courtenay ( 1999 ) Michael Gambon ( 2000 ) Michael Gambon ( 2001 ) Michael Gambon ( 2002 ) Albert
Finney ( 2003 ) Bill Nighy ( 2004 ) Rhys Ifans ( 2005 ) Mark Rylance
</item 3>

<item 4>
Sing (2016 American film)
Scarlett Johansson as Ash , a teenage porcupine punk rocker who takes part in an alternative - rock music duo with her boyfriend Lance . John C. Reilly as Eddie
Noodleman , a sheep and Buster 's friend who doubts the future of the theater . Tori Kelly as Meena , a teenage elephant with an exquisite singing voice and
severe stage fright . Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
Jennifer Saunders as Nana Noodleman , a sheep and Eddie 's grandmother who was a singer in her glory days . Jennifer Hudson as Young Nana Garth Jennings as Miss
Crawly , an elderly iguana with a glass eye who is Buster 's administrative assistant . Peter Serafinowicz as Big Daddy , a gorilla gang leader who wants his
son Johnny to follow in his crime business . Nick Kroll as Gunter , a passionate dancing pig who is partnered with Rosita for the show . Beck Bennett as Lance ,
a porcupine and Ash 's boyfriend .
</item 4>

<item 5>
Robbie Coltrane
Jaggers 2014 Effie Doctor Television ( edit ) Year Title Role Notes 1979 Play for Today Jimmie `` Waterloo Sunset '' 1980 The Lost Tribe Border Post Guard ``
Keep Us Alive '' 1981 Metal Mickey Jason `` Mickey the Demon Barber '' 1981 -- 1984 A Kick Up the Eighties All ten episodes 1981 Keep It in the Family Mr.
</item 5>

<item 6>
Geoffrey Palmer (actor)
Priestley at the Royal National Theatre ( 1974 ) Radio ( edit ) At Home With The Snails ( 2001 -- 2002 ) Les Miserables as Inspector Javert ( 2002 ) The Man Who
Was Thursday ( 2005 ) High Table , Lower Orders ( 2005 -- 2006 ) The Maltby Collection ( 2007 -- 2009 ) A Murder of Quality ( 2009 ) North by Northamptonshire (
2011 - 2012 ) Two Pipe Problems : The Case of the Missing Meerschaum as Mortimer Tregennis ( 2011 ) Television ( edit ) The Army Game ( 1958 -- 1960 ) as
Various Characters The Avengers : `` Propellant 23 '' ( 1962 ) as Paul Manning `` Man with Two Shadows '' ( 1963 ) as Dr.
</item 6>

<item 7>
Robbie Coltrane
Sgt . Troy 1985 Defence of the Realm Leo McAskey 1986 Caravaggio Scipione 1986 Mona Lisa Thomas Eat the Rich Jeremy 1988 Fruit Machine , The The Fruit Machine
Annabelle 1989 Henry V Falstaff 1989 Bert Rigby , You 're a Fool Sid Trample 1989 Let It Ride Ticket Seller 1989 Danny , the Champion of the World Victor Hazell
1989 Slipstream Montclaire 1990 Midnight Breaks Fat 1990 Nuns on the Run Charlie McManus / Sister Inviolata 1990 Perfectly Normal Alonzo Turner 1991 Pope Must
Die , The The Pope Must Die The Pope 1991 Triple Bogey on a Par Five Hole Steffano Baccardi Oh , What a Night Todd Nominated -- Genie Award for Best Performance
by an Actor in a Supporting Role 1993 Boswell & Johnson 's Tour of the Western Isles Dr. Samuel Johnson 1993 Adventures of Huck Finn , The The Adventures of
Huck Finn Duke 1995 GoldenEye Valentin Dmitrovich Zukovsky 1997 Buddy Dr.
</item 7>

<item 8>
Robbie Coltrane
( 2004 ) Rhys Ifans ( 2005 ) Mark Rylance ( 2006 ) Jim Broadbent ( 2007 ) Andrew Garfield ( 2008 ) Stephen Dillane ( 2009 ) Kenneth Branagh ( 2010 ) Daniel
Rigby ( 2011 ) Dominic West ( 2012 ) Ben Whishaw ( 2013 ) Sean Harris ( 2014 ) Jason Watkins ( 2015 ) Mark Rylance ( 2016 ) Adeel Akhtar ( 2017 ) VIAF :
107686124 LCCN : no95038681 ISNI : 0000 0001 1002 5330 GND : 140684794 SUDOC : 110194942 BNF : cb14031105k ( data ) SNAC : w6320rb1 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Robbie_Coltrane&oldid=822199192 '' Categories : 21st - century Scottish male actors 1950 births Living people Alumni
of the University of Edinburgh BAFTA winners ( people ) Alumni of the Glasgow School of Art The Comic Strip Officers of the
</item 8>

<item 9>
Geoffrey Palmer (actor)
Terence `` A Surfeit of H2O '' ( 1965 ) as Martin Smythe The Saint : `` The Rough Diamonds '' ( 1963 ) as Pete Ferguson Gideon 's Way ( TV Series ) `` The Alibi
Man '' ( 1965 ) as Jeff Grant The Baron : `` Masquerade '' ( 1966 ) as Anstruther `` The Killing '' ( 1966 ) as Anstuther The Wednesday Play : Cathy Come Home (
1966 ) as Property Agent Mrs Thursday ( 1966 ) as Henry Baxter Doctor Who : Doctor Who and the Silurians ( 1970 ) as Masters The Mutants ( 1972 ) as
Administrator `` Voyage of the Damned '' ( 2007 ) as Captain Hardaker Colditz ( 1972 ) as Doc The Fall and Rise of Reginald Perrin ( 1976 -- 1979 ) as Jimmy
Anderson Butterflies ( 1978 -- 1983 ) as Ben Parkinson The Professionals ( 1978 ) as Sinclair in `` Where The Jungle Ends '' Fawlty Towers : `` The Kipper and
the Corpse '' ( 1979 ) as Dr.
</item 9>

<item 10>
Geoffrey Palmer (actor)
Brown ( 1997 ) , and Tomorrow Never Dies ( 1997 ) . Contents ( hide ) 1 Career 2 Personal life 3 Awards and recognition 4 Appearances 4.1 Stage 4.2 Radio 4.3
Television 4.4 Film 4.5 Recordings ( spoken word ) 5 References 6 External links Career ( edit ) Palmer 's early television appearances included a variety of
roles in Granada Television 's The Army Game , two episodes of The Baron and as a property agent in Cathy Come Home . Getting a major break in John Osborne 's
West of Suez at the Royal Court with Ralph Richardson , he then acted in major productions at the Royal Court and for the National Theatre Company and was
directed by Laurence Olivier in J.B. Priestley 's Eden End . Palmer found the play so boring , however , that it put him off a stage career for good .
</item 10>

<item 11>
Robbie Coltrane
South Atlantic Raiders GLC : The Carnage Continues . The Pope Must Die Detectives on the Edge of a Nervous Breakdown Churchill : The Hollywood Years The Hunt
for Tony Blair Related articles Bad News Bad News ( album ) Bootleg 20th Century Coyote French and Saunders BAFTA TV Award for Best Actor Paul Rogers ( 1955 )
Peter Cushing ( 1956 ) Michael Gough ( 1957 ) Michael Hordern ( 1958 ) Donald Pleasence ( 1959 ) Patrick McGoohan ( 1960 ) Lee Montague ( 1961 ) Rupert Davies (
1962 ) Harry H. Corbett ( 1963 ) Alan Badel ( 1964 ) Patrick Wymark ( 1965 ) Alan Badel ( 1966 ) Warren Mitchell ( 1967 ) Eric Porter ( 1968 ) Roy Dotrice (
1969 ) Edward Woodward ( 1970 ) Keith Michell ( 1971 ) John Le Mesurier ( 1972 ) Anthony Hopkins ( 1973 ) Frank Finlay ( 1974 ) Peter Barkworth ( 1975 ) John
Hurt ( 1976 ) Derek Jacobi ( 1977 )
</item 11>

<item 12>
The Curious Incident of the Dog in the Night-Time
On 19 December 2013 , during a performance of The Curious Incident at the Apollo , parts of the ceiling fell down injuring around 80 of the over 700 patrons
inside . The production re-opened at the Gielgud Theatre on 24 June 2014 . The new West End cast was led by Sion Daniel Young as Christopher Boone , with
Rebecca Lacey as Siobhan , Nicolas Tennant as Ed , Mary Stockley as Judy , Jacqueline Clarke as Mrs Alexander , Indra Ové as Mrs Shears , Stephen Beckett as
Roger Shears , Matthew Trevannion as Mr Thompson , Pearl Mackie as No. 40 / Punk Girl , Sean McKenzie as Reverend Peters and Kaffe Keating plays alternate
Christopher . They were joined by Mark Rawlings , Penelope McGhie , Naomi Said and Simon Victor . An adaptation and translation into Spanish by María Renée
Prudencio played at the Teatro de los Insurgentes in Mexico City in June 2014 . The character of Christopher was played by Luis Gerardo Méndez and by Alfonso
Dosal on alternate days .
</item 12>

<item 13>
Geoffrey Palmer (actor)
Two sitcom roles brought him attention in the 1970s : the hapless brother - in - law of Reggie Perrin in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) ,
and the phlegmatic Ben Parkinson in Carla Lane 's Butterflies ( 1978 -- 83 ) . He has continued to appear in productions written by Perrin creator David Nobbs ,
the latest being the radio comedy The Maltby Collection . He starred opposite Judi Dench for over a decade in the BBC situation comedy As Time Goes By ( 1992 --
2005 ) . During this time he also appeared with Dench in other productions , including the James Bond film Tomorrow Never Dies , in which he portrayed Admiral
Roebuck , and Mrs. Brown , playing Sir Henry Ponsonby to Dench 's Queen Victoria . He played Doctor Price in the Fawlty Towers episode `` The Kipper and the
Corpse '' , determined to get breakfast amidst the confusion caused by the death of a guest and Basil 's inept way of handling the emergency .
</item 13>

<item 14>
Geoffrey Palmer (actor)
( 1973 ) as Examinator Doctor / Basil Keyes The Battle of Billy 's Pond ( 1976 ) - First Policeman The Outsider ( 1979 ) as Colonel Wyndham The Honorary Consul
( 1983 ) as Belfrage : British Ambassador A Zed & Two Noughts ( 1985 ) as Fallast Clockwise ( 1986 ) as Headmaster A Fish Called Wanda ( 1988 ) as Judge Hawks (
1988 ) as SAAB Salesman The Madness of King George ( 1994 ) as Warren Mrs. Brown ( 1997 ) as Henry Ponsonby Tomorrow Never Dies ( 1997 ) as Admiral Roebuck
Stiff Upper Lips ( 1998 ) as His Butler 's Voice Anna and the King ( 1999 ) as Lord John Bradley Rat ( 2000 ) as The Doctor Peter Pan ( 2003 ) as Sir Edward
Quiller Couch Picadilly Jim ( 2005 ) - Bayliss The Pink Panther 2 ( 2009 ) as Joubert W.E. ( 2011 ) as Stanley Baldwin Lost Christmas ( 2011 ) as Dr.
</item 14>

<item 15>
Geoffrey Palmer (actor)
Geoffrey Palmer ( actor ) - wikipedia Geoffrey Palmer ( actor ) Jump to : navigation , search Geoffrey Palmer OBE Palmer performing at A Breath of Fresh Air ,
June 2008 ( 1927 - 06 - 04 ) 4 June 1927 ( age 90 ) London , England Occupation Actor Years active 1958 -- present Spouse ( s ) Sally Green ( m . 1963 )
Children 2 , including Charles Palmer Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms
playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time
Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow
Never Dies ( 1997 ) .
</item 15>

<item 16>
Geoffrey Palmer (actor)
as Field Marshal Douglas Haig Inspector Morse : `` The Infernal Serpent '' ( 1990 ) as Matthew Copley - Barnes Bergerac ( 1990 ) `` Roots of Evil '' as Nigel
Carter As Time Goes By ( 1992 -- 2005 ) as Lionel Hardcastle The Legacy of Reginald Perrin ( 1996 ) as Jimmy Anderson Alice Through the Looking Glass ( 1998 )
as White King The Savages ( 2001 ) as Donald The 1940s House ( 2001 ) as Narrator Absolute Power ( 2003 ) as Lord Harcourt Grumpy Old Men ( 2003 -- 2004 , 2006
) as Narrator He Knew He Was Right ( 2004 ) as Sir Marmaduke Rowley Grumpy Old Holidays ( 2006 ) as Narrator Ashes to Ashes : `` Episode 8 '' ( 2008 ) ; as Lord
Scarman The Long Walk to Finchley ( 2008 ) ;
</item 16>

<item 17>
Robbie Coltrane
He played the part of Falstaff in Kenneth Branagh 's Henry V ( 1989 ) He co-starred with Eric Idle in Nuns on the Run ( 1990 ) , and played the Pope in The Pope
Must Die ( 1991 ) . He also played a would - be private detective obsessed with Humphrey Bogart in the TV play The Bogie Man . His roles continued in the 1990s
with the TV series Cracker ( 1993 -- 1996 , returning in 2006 for a one - off special ) , in which he starred as forensic psychologist Dr. Edward `` Fitz ''
Fitzgerald . The role won him three BAFTA awards . Roles in bigger films followed ; the James Bond films GoldenEye ( 1995 ) and The World Is Not Enough ( 1999 )
, a supporting role in From Hell ( 2001 ) , as well as half - giant Rubeus Hagrid in the Harry Potter films ( 2001 -- 2011 ) . J.K.
</item 17>

<item 18>
Gina Tognoni
Watros ( 1998 ) Susan Lucci ( 1999 ) Susan Flannery ( 2000 ) Martha Byrne ( 2001 ) Susan Flannery ( 2002 ) Susan Flannery ( 2003 ) Michelle Stafford ( 2004 )
Erika Slezak ( 2005 ) Kim Zimmer ( 2006 ) Maura West ( 2007 ) Jeanne Cooper ( 2008 ) Susan Haskell ( 2009 ) Maura West ( 2010 ) Laura Wright ( 2011 ) Heather
Tom ( 2012 ) Heather Tom ( 2013 ) Eileen Davidson ( 2014 ) Maura West ( 2015 ) Mary Beth Evans ( 2016 ) Gina Tognoni ( 2017 ) Daytime Emmy Award for Outstanding
Supporting Actress in a Drama Series Suzanne Rogers ( 1979 ) Francesca James ( 1980 ) Jane Elliot ( 1981 ) Dorothy Lyman ( 1982 ) Louise Shaffer ( 1983 ) Judi
Evans ( 1984 ) Beth Maitland ( 1985 ) Leann Hunley ( 1986 ) Kathleen Noone ( 1987 ) Ellen Wheeler ( 1988 ) Nancy
</item 18>

<item 19>
Robbie Coltrane
Conway `` A Matter of Principle '' 1982 Sin on Saturday 1982 Five Go Mad in Dorset Female shopkeeper / Male gypsy Season 1 , Episode 1 of The Comic Strip
Presents Are You Being Served Dynamite - truck driver on CB Radio `` Calling All Customers '' Alfresco various 1984 The Young Ones Doctor in Episode `` Bambi ''
, Bouncer in Episode `` Oil '' Blackadder the Third Samuel Johnson `` Ink and Incapability '' Tutti Frutti Danny McGlone Nominated -- British Academy Television
Award for Best Actor 1988 Blackadder 's Christmas Carol The Spirit of Christmas 1989 The Robbie Coltrane Special LWT comedy Special 1990 Danny Champion of the
World Victor Hazell 1991 Screen One Psychiatrist Liam Kane `` Alive And Kicking '' 1993 The Legend of Lochnagar The old man TV film , voice 1993 -- 1995 2006
Cracker Dr.
</item 19>

<item 20>
Stranger Things
season 5 , part II Bowen Brandt Cranston Crawford Fletcher Fraser Gunn Metzler Mitte Norris Odenkirk Paul Plemons Quezada Rankin Sane 2014 : Downton Abbey ,
series 4 Bonneville Carmichael Carter Coyle Dockery Doyle Froggatt James James - Collier Leech Logan McGovern McShera Milne Robb Smith Speleers Theobold Wilton
2015 : Downton Abbey , series 5 Bonneville Carmichael Carter Cassidy Coyle Dockery Doyle Froggatt James James - Collier Leech Logan McGovern McShera Nicol
Ovenden Smith Wilton 2016 : Stranger Things , season 1 Brown Buono Chrest Dyer Harbour Heaton Keery Matarazzo McLaughlin Modine Morgan Reynolds Ryder Schnapp
Steger Wolfhard 2017 : This Is Us , season 1 / season 2 Baker Breckenridge Brown Chavis Hartley Herman Jones Metz Moore Sullivan Ventimiglia Watson Zeile
Complete list ( 1994 -- 1999 ) ( 2000 -- 2009 ) ( 2010 -- present ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=37d7e3309dc5e1b4 ===

=== ITEM id=3ea46d88415def67 ===
Gold sentences and facts:
Sentence 0: Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss is a book written in 2003 by Dr. Joel Fuhrman, which he revised in 2011.
  Fact 0.0: Eat to Live is a book.
  Fact 0.1: The full title of Eat to Live is 'Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss'.
  Fact 0.2: Eat to Live was written in 2003.
  Fact 0.3: Eat to Live was written by Dr. Joel Fuhrman.
  Fact 0.4: Dr. Joel Fuhrman revised Eat to Live in 2011.
Sentence 1: Joel Fuhrman (born December 2, 1953) is an American celebrity doctor who advocates what he calls a micronutrient-rich diet.
  Fact 1.0: Joel Fuhrman was born on December 2, 1953.
  Fact 1.1: Joel Fuhrman is American.
  Fact 1.2: Joel Fuhrman is a celebrity doctor.
  Fact 1.3: Joel Fuhrman advocates a diet that he calls a micronutrient-rich diet.

Retrieved items:
<item 1>
A collection of brief profiles and reference entries spans scholars, artists, literary groups, scientists, companies, technologies, diets, legal and medical
concepts, and institutions worldwide. Highlights include Wale Adebanwi, Witmer Stone, Oxford’s Inklings, Panera, Genpact, Bell Labs, Embase, and diverse
universities and hospitals. Topics range from Albania and real estate finance to genetics, computing, polymers, education, public health, and mortgage relief.
It contrasts sustainable weight management
</item 1>

<item 2>
Diet food
Diet food (or dietetic food) refers to any food or beverage whose recipe is altered to reduce fat, carbohydrates, and/or sugar in order to make it part of a
weight loss program or diet.

 Such foods are usually intended to assist in weight loss or a change in body type, although bodybuilding supplements are designed to aid in gaining weight or
muscle.
</item 2>

<item 3>
Management of obesity
Management of obesity can include lifestyle changes, medications, or surgery.

 The main treatment for obesity consists of dieting and physical exercise.

 Diet programs may produce weight loss over the short term, but maintaining this weight loss is frequently difficult and often requires making exercise and a
lower calorie diet a permanent part of an individual's lifestyle.

 Success rates of long-term weight loss maintenance with lifestyle changes are low, ranging from 2 to 20%.

 Dietary and lifestyle changes are effective in limiting excessive weight gain in pregnancy and improve outcomes for both the mother and the child.

 The National Institutes of Health recommend a weight loss goal of 5% to 10% of the person's current weight over six months.
</item 3>

<item 4>
Sounds True
Sounds True is a multimedia publishing company founded in 1985 by Tami Simon, with the mission of disseminating spiritual wisdom.

 The company is based in Louisville, Colorado, near Boulder, Colorado.

 The company publishes over 800 spoken-word audio and music recordings, books, multimedia learning resources, and online educational programs from those
prominent in the fields of spirituality, psychology, health, and healing, including NY-Times bestselling authors Eckhart Tolle, Pema Chodron, Geneen Roth, Jon
Kabat-Zinn, Clarissa Pinkola Estés, Andrew Weil, Brené Brown, and Caroline Myss.

 The company organizes and hosts an annual event, dedicated to personal growth and spiritual transformation, called The Wake Up Festival, in August of each
year, in Estes Park, Colorado.
</item 4>

<item 5>
Joel Fuhrman
Joel Fuhrman (born December 2, 1953) is an American celebrity doctor who advocates what he calls a micronutrient-rich diet.
</item 5>

<item 6>
Judy Mazel
Judy Mazel (December 20, 1943 – October 12, 2007) was the American weight loss advocate and author of the ""The Beverly Hills Diet"", which became a 1981 best
seller and a nationwide diet craze.

 Judy Mazel was a devout practicing Jew and was raised in a conservative Ashkenazi Jewish home.
</item 6>

<item 7>
Diet in Hinduism
Diet in Hinduism varies with its diverse traditions.

 The ancient and medieval Hindu texts do not explicitly prohibit eating meat, but they do strongly recommend ahimsa—non-violence against all life forms
including animals.

 Many Hindus prefer a vegetarian or lacto-vegetarian lifestyle, and methods of food production that are in sync with nature, compassionate, and respectful of
other life forms as well as nature.
</item 7>

<item 8>
Scarsdale diet
The Scarsdale diet is a fad diet designed for weight loss created in the 1970s by Herman Tarnower, named for the town in New York where he practiced cardiology,
described in the book "The Complete Scarsdale Medical Diet plus Dr. Tarnower's Lifetime Keep-Slim Program", which Tarnower wrote with an author of self-help
books, Sam Sinclair Baker.

 The diet carries potential health risks and does not instill the kind of healthy eating habits required for sustainable weight loss.
</item 8>

<item 9>
Nedal Hussein
Nedal "Skinny" Hussein (born 1 December 1977) is an Australian professional bantam/super bantam/feather/super feather/Lightweight boxer of the 1990s and 2000s
who won the Australian super bantamweight title, Australian bantamweight title, International Boxing Federation (IBF) Pan Pacific featherweight title, World
Boxing Federation (WBF) featherweight title, World Boxing Union (WBU) super bantamweight title, World Boxing Organization (WBO) Asia Pacific super featherweight
title, International Boxing Federation (IBF) Pan Pacific super featherweight title, International Boxing Organization (IBO) Inter-Continental super
featherweight title, and Commonwealth super bantamweight title, and was a challenger for the World Boxing Council (WBC) International super bantamweight title
against Manny Pacquiao, World Boxing Council (WBC) super bantamweight title against Óscar Larios, World Boxing Organization (WBO) featherweight title against
Scott Harrison, Oriental and Pacific Boxing Federation (OPBF) featherweight title against Hiroyuki Enoki,
</item 9>

<item 10>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 10>

<item 11>
Michael Yessis
Michael Yessis is a teacher, sports performance trainer, biomechanist, and author.

 He earned a Ph.D. from the University of Southern California.

 He has done work translating, adapting, and implementing sports training methodology from the former Soviet Union, including work by Yuri Verkhoshansky,
Anatoliy Bondarchuk, and Vladimir Issurin, for over fifty years.

 Yessis has worked extensively with professional and amateur athletes, including Marv Marinovich, Evander Holyfield, Dianne DeNecochea, Jose Luiz Barbosa, and
others in over 50 years of active work.

 Yessis worked with the Los Angeles Rams and Los Angeles Raiders professional football teams, as well as Team USA Volleyball.

 Muscle & Fitness Magazine referred to Yessis as a “legendary biomechanist.”
</item 11>

<item 12>
Eat to Live
Eat to Live: The Amazing Nutrient-Rich Program for Fast and Sustained Weight Loss is a book written in 2003 by Dr. Joel Fuhrman, which he revised in 2011.

 The book offers a formula: health = nutrients / calories.
</item 12>

<item 13>
Weight Wins
Weight Wins is a UK weight loss business which has developed and commercialised the concept of personal contracts for weight loss.

 The company has attracted attention from UK and international media for its ‘Pounds for Pounds’ weight loss programme and for operating the first trial by the
UK’s National Health Service (NHS) of a weight loss incentive programme.
</item 13>

<item 14>
Weight loss
Weight loss, in the context of medicine, health, or physical fitness, refers to a reduction of the total body mass, due to a mean loss of fluid, body fat or
adipose tissue or lean mass, namely bone mineral deposits, muscle, tendon, and other connective tissue.

 Weight loss can either occur unintentionally due to malnourishment or an underlying disease or arise from a conscious effort to improve an actual or perceived
overweight or obese state.

 "Unexplained" weight loss that is not caused by reduction in calorific intake or exercise is called cachexia and may be a symptom of a serious medical
condition.

 Intentional weight loss is commonly referred to as slimming.
</item 14>

<item 15>
A collection of reference entries spanning Japanese media, anime, manga, games, science fiction, and practical health topics. It profiles authors and series
including Lois McMaster Bujold’s Vorkosigan Saga and Orson Scott Card’s Ender books; covers Asimov, awards, conventions, and anthologies; contrasts a healthy
weight-management program with the Scarsdale fad diet; and surveys Atari computers, D&D sets, board and video games, and their creators, histories, and
mechanics
</item 15>

<item 16>
Rochelle Buffenstein
Rochelle (Shelley) Buffenstein is a staff scientist at Calico, an Alphabet, Inc. funded research outfit investigating aging.

 Previously, she had been a professor of Physiology at theBarshop Institute for Longevity and Aging Studies at the University of Texas Health Science Center at
San Antonio.

 Her research focuses on comparative vertebrate physiology, energetics, cancer biology, and aging.

 She has worked with marsupials, mole-rats, tenrecs, bats, subterranean mammals, and primates.

 Her best known work involves exceptional aging -- specifically, why naked mole-rats live for so much longer than other rodents.

 Her lab has investigated theories of aging including oxidative damage theory, the advanced glycation end product theory, and the telomere theory.
</item 16>

<item 17>
Eat Smart, Move More, Weigh Less
Eat Smart, Move More, Weigh Less is a 15-week adult weight management program that uses strategies based on evidence for weight loss and/or weight maintenance.

 The Eat Smart Move More Weigh Less classes focus on the 12 evidence-based eating and physical activity behaviors for weight management.

 The program does not provide a prescriptive diet plan, it teaches small lifetime changes.

 The program teaches mindfulness as a strategy to become more aware of eating and physical activity.

 Eat Smart, Move More, Weigh Less includes methods for planning and tracking healthy eating and physical activity behaviors.

 In 2007, Eat Smart, Move More, Weigh Less curriculum was developed by a writing team from NC State University and NC Division of Public Health.

 A complete listing of authors and their respective affiliations can be found on the program website.

 The 15-lesson curriculum was peer reviewed by state and local nutrition and physical activity professionals, representatives from the medical community, and a
CDC project officer.
</item 17>

<item 18>
Very-low-calorie diet
Very low calorie diet (VLCD) is a diet with very or extremely low daily food energy consumption.

 It is defined as a diet of 800 kcal per day or less.

 VLCDs are formulated, nutritionally complete, liquid meals containing 800 kilocalories or less per day.

 VLCDs also contain the recommended daily requirements for vitamins, minerals, trace elements, fatty acids and protein.

 Carbohydrate may be entirely absent, or substituted for a portion of the protein; this choice has important metabolic effects.

 The VLCD products are usually a powder which is mixed with water or another low-food-energy liquid.

 The VLCD is prescribed on a case to case basis for rapid weight loss (about 1.5 to 2.5 kilograms or 3 to 5 pounds per week) in people with Body Mass Index of
30 and above.

 The health care provider can recommend the diet to a patient with a BMI between 27 and 30 if the medical complications the patient has due to being overweight
present serious health risks.

 It results in 4% more weight loss over the short term as compared to control.
</item 18>

<item 19>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 19>

<item 20>
**Eat Smart, Move More, Weigh Less** is a 15-week, evidence-based program teaching 12 eating and activity behaviors, mindfulness, and planning/tracking—not a
restrictive diet. Developed in 2007 by NC State and state public-health staff, its curriculum was professionally reviewed. The **Scarsdale diet** is a risky
1970s fad diet that does not promote sustainable habits. Obesity management includes lifestyle changes, medication, or surgery; NIH recommends losing 5–
</item 20>
=== END ITEM id=3ea46d88415def67 ===

=== ITEM id=f7c24ab7711455ca ===
Gold sentences and facts:
Sentence 0: Mirrors is a 2008 supernatural horror film directed by Alexandre Aja, starring Kiefer Sutherland, Paula Patton, and Amy Smart.
  Fact 0.0: Mirrors is a 2008 supernatural horror film.
  Fact 0.1: Mirrors was directed by Alexandre Aja.
  Fact 0.2: Kiefer Sutherland starred in Mirrors.
  Fact 0.3: Paula Patton starred in Mirrors.
  Fact 0.4: Amy Smart starred in Mirrors.
Sentence 1: Paula Maxine Patton (born December 5, 1975) is an American actress.
  Fact 1.0: Paula Maxine Patton was born on December 5, 1975.
  Fact 1.1: Paula Maxine Patton is an American actress.

Retrieved items:
<item 1>
Mirrors (film)
Mirrors is a 2008 supernatural horror film directed by Alexandre Aja, starring Kiefer Sutherland, Paula Patton, and Amy Smart.

 The film was first titled "Into the Mirror", but the name was later changed to "Mirrors".

 Filming began on May 1, 2007, and it was released in American theaters on August 15, 2008.
</item 1>

<item 2>
Paula Patton
Paula Maxine Patton (born December 5, 1975) is an American actress.

 Patton made her film debut in the 2005 comedy film "Hitch" and starred in the epic fantasy film "Warcraft" (2016), based on the game series of the same name.

 Patton has also been the female lead in "Déjà Vu" (2006), "" (2011) and "2 Guns" (2013), and appeared in the critically acclaimed "Precious" (2009).
</item 2>

<item 3>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 3>

<item 4>
Just Friends
Just Friends is a 2005 American romantic comedy film directed by Roger Kumble, written by Adam 'Tex' Davis and starring Ryan Reynolds, Amy Smart, Anna Faris,
Chris Klein and Christopher Marquette.

 The plot focuses on a formerly overweight high school nerd (Reynolds) who attempts to free himself from the friend zone after reconnecting with his lifelong
crush and best friend (Smart) while visiting his hometown for Christmas.
</item 4>

<item 5>
Hitch (film)
Hitch is a 2005 American romantic comedy film directed by Andy Tennant and starring Will Smith.

 The film, which was written by Kevin Bisch, co-stars Eva Mendes, Kevin James, and Amber Valletta.

 Smith plays the main fictional character of the film, Alex "Hitch" Hitchens, who is a professional dating consultant who makes a living teaching men how to woo
women.

 The film was released on February 11, 2005 by Columbia Pictures.
</item 5>

<item 6>
Ela, Hela and The Hitch
Ela, Hela, and the Hitch is a play by Václav Havel.

 The play was written for the Artistic Director of the Theatre on the Balustrade, Ivan Vyskočil, as part of a longer evening, entitled "Hitchhiking".

 Along with "Ela, Hela, and the Hitch", Havel also wrote a sketch called "Motormorphosis".

 Reportedly, Vyskočil altered Havel’s sketches for the performance, though the original text was discovered by a Czech theater scholar, Lenka Jungmannová.

 "Motormorphosis", in a translation by Carol Rocamora, was performed at the Havel Festival in 2006, a world premiere of the text as written.

 "Ela, Hela, and the Hitch" premiered in an English translation by Edward Einhorn following a revival of "Motormorphosis" at New York’s Bohemian National Hall
in 2011.
</item 6>

<item 7>
Sexual Life
Sexual Life is a 2005 comedy-drama, independent film written and directed by Ken Kwapis, who would go on to chronicle modern romantic life in the better-known
"He's Just Not That Into You" in 2009.

 Produced by Ken Aguado and distributed by Showtime Independent Films.

 Cast members include Azura Skye, Carla Gallo, Anne Heche, Elizabeth Banks, Tom Everett Scott, and Steven Weber.
</item 7>

<item 8>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 8>

<item 9>
Are We Done Yet?
Are We Done Yet?

 is a 2007 American family comedy film starring Ice Cube.

 The film is a remake of the Cary Grant comedy "Mr. Blandings Builds His Dream House" and a sequel to the 2005 comedy "Are We There Yet?

" The film was directed by Steve Carr from a screenplay by Hank Nelken.

 It was produced by Revolution Studios and RKO Pictures and distributed by Columbia Pictures.

 The film was shot on location in Tsawwassen, British Columbia, Canada, but is set in Newberg, Oregon, United States.
</item 9>

<item 10>
License to Wed
License to Wed is a 2007 American romantic comedy film starring Robin Williams, Mandy Moore and John Krasinski, and directed by Ken Kwapis.

 The film was released in theaters on July 3, 2007.
</item 10>

<item 11>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 11>

<item 12>
Heather Burns
Heather Burns (born April 7, 1975) is an American actress, known for her role as Miss Rhode Island in the 2000 film "Miss Congeniality".

 Her other film appearances include "You've Got Mail" (1998), "Two Weeks Notice" (2002) and "Bewitched" (2005).
</item 12>

<item 13>
Bride and Prejudice
Bride and Prejudice is a 2004 romantic drama film directed by Gurinder Chadha.

 The screenplay by Chadha and Paul Mayeda Berges is a Bollywood-style adaptation of "Pride and Prejudice" by Jane Austen.

 It was filmed primarily in English, with some Hindi and Punjabi dialogue.

 The film released in the United States on 11 February 2005 and was well received by critics.
</item 13>

<item 14>
In the Mirror of Maya Deren
The documentary In the Mirror of Maya Deren ("Im Spiegel der Maya Deren", 2002) is a film about avant garde filmmaker Maya Deren (1917-1961) by Austrian film
maker Martina Kudlacek.

 It is based on the biography "The Legend of Maya Deren".
</item 14>

<item 15>
Cracks (film)
Cracks is a 2009 independent drama psychological thriller film starring Eva Green, James McGovern, Juno Temple, María Valverde, and Imogen Poots, which was
released theatrically in the UK and Ireland on 4 December 2009.

 In the United States it was released by IFC Films on 18 March 2011, and premiered on Showtime in late 2011.
</item 15>

<item 16>
These Old Broads
These Old Broads is a 2001 television film written by Carrie Fisher and starring her mother Debbie Reynolds, as well as Shirley MacLaine, Joan Collins, and
Elizabeth Taylor in her final film role.

 In a 2001 BBC "Omnibus" documentary about Elizabeth Taylor, Shirley MacLaine says that Julie Andrews and Lauren Bacall were originally planned to be in the
movie.

 The role of Miriam Hodges was originally offered to June Allyson.
</item 16>

<item 17>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 17>

<item 18>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 18>

<item 19>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 19>

<item 20>
Mira Nair
Mira Nair (born 15 October 1957) is an Indian American filmmaker based in New York City.

 Her production company, Mirabai Films, specializes in films for international audiences on Indian society, whether in the economic, social or cultural spheres.

 Among her best known films are "Mississippi Masala", "The Namesake", the Golden Lion-winning "Monsoon Wedding" and "Salaam Bombay!

", which was nominated for the Academy Award for Best Foreign Language Film.
</item 20>
=== END ITEM id=f7c24ab7711455ca ===
