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

This file has 2 items.

=== ITEM id=9126077f1e3b4f8b ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma (Spanish for "Hill House") is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.1: Casa Loma is now a historic house museum and landmark.
  Fact 0.2: Casa Loma was constructed from 1911 to 1914.
  Fact 0.3: Casa Loma was constructed as a residence for financier Sir Henry Pellatt.
  Fact 0.4: The architect of Casa Loma was E. J. Lennox.
  Fact 0.5: E. J. Lennox designed several other city landmarks.
  Fact 0.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 1.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 1.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 1.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop.
  Fact 1.3: The Animex workshop will be held at Visual Arts Brampton Creative Studio.
Sentence 2: Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana that premiered on Treehouse TV and Nick Jr. on March 31, 2003. It was based on David Kirk's book series of the same name and serves as the pilot to the show "Miss Spider's Sunny Patch Friends". Voices included Brooke Shields, Rick Moranis and Tony Jay. The characters are CGI animated insects and arachnids in a relatively natural setting, but with anthropomorphic qualities appropriate for a children's story.
  Fact 2.0: Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana.
  Fact 2.1: Miss Spider's Sunny Patch Kids premiered on Treehouse TV and Nick Jr. on March 31, 2003.
  Fact 2.2: Miss Spider's Sunny Patch Kids was based on David Kirk's book series of the same name.
  Fact 2.3: Miss Spider's Sunny Patch Kids serves as the pilot to the show "Miss Spider's Sunny Patch Friends".
  Fact 2.4: Voices in Miss Spider's Sunny Patch Kids included Brooke Shields, Rick Moranis and Tony Jay.
  Fact 2.5: The characters are CGI animated insects and arachnids in a relatively natural setting.
  Fact 2.6: The characters have anthropomorphic qualities appropriate for a children's story.

Retrieved items:
<item 1>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 1>

<item 2>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 2>

<item 3>
Block Drug
Block Drug Company was a pharmaceutical company based in Jersey City, New Jersey, United States, that specialized in dental care products. Its most popular
products included Polident denture cleanser, Poli-Grip denture adhesive, Dentu-Creme denture toothpaste, Nytol sleeping pill, Tegrin medicated shampoo for
psoriasis, Lava hand soaps (acquired from Procter & Gamble), Beano and Phazyme anti-gas products, Balmex diaper rash ointments, and Sensodyne desensitizing
toothpaste.
</item 3>

<item 4>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 4>

<item 5>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 5>

<item 6>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 6>

<item 7>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 7>

<item 8>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 8>

<item 9>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 9>

<item 10>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 10>

<item 11>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 11>

<item 12>
Disney Parks, Experiences and Products
Disney Parks, Experiences and Products, Inc., formerly Walt Disney Parks and Resorts Worldwide, Inc. and informally known as Disney Parks, is one of The Walt
Disney Company's four major business segments and a subsidiary. It was founded in 1971, following the opening of Magic Kingdom at Walt Disney World Resort in
Bay Lake, Florida just outside of Orlando, Florida.
</item 12>

<item 13>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 13>

<item 14>
Market Square (High Point, North Carolina)
Market Square is a furniture showroom complex in High Point, North Carolina, owned by International Market Centers which is the largest building in North
Carolina on the National Register of Historic Places (NRHP), and the sixth largest in the United States. Known also as Tomlinson Chair Manufacturing Company
Complex, it was listed on the NRHP under that name. The former manufacturing complex includes the oldest factory building in the city, and its renovation has
been credited with making High Point a successful furniture exhibition center. A 16-story addition in 1990 is one of the city's tallest buildings.
</item 14>

<item 15>
Tejo Power Station (history)
The location chosen for this new building was plotted where the original Tejo Power Station still stood. Despite being made up of a combination of workshops and
warehouses, before demolishing it, a new location had to be found to accommodate these roles that were complementary but indispensable to the plant's operation.
Thus the decision was made to purchase the property and buildings where the old sugar refinery Senna Sugar Estates, Ltd. (owned by the "Companhia de Açúcar de
Moçambique" - Mozambique Sugar Company¬) used to lie, located on the power station's east side.
</item 15>

<item 16>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 16>

<item 17>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 17>

<item 18>
Union Mill Complex
The Union Mill Complex, (also Bischoff's Chocolate Factory), is located at the junction of Milton Avenue (NY 50) and Prospect Street in Ballston Spa, New York,
United States. It is a complex of three late 19th-century brick buildings on a 4-acre (1.6 ha) lot, and the ruins of a dam.
</item 18>

<item 19>
Gwen Stacy
The character has been portrayed by Bryce Dallas Howard in the 2007 film Spider - Man 3 and by Emma Stone in the 2012 reboot film The Amazing Spider - Man and
its sequel The Amazing Spider - Man 2. In the upcoming 2018 film Spider - Man: Into the Spider - Verse, the character will be voiced by Hailee Steinfeld.
</item 19>

<item 20>
Glumpers
Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one
season, which has 104 episodes of 2 minutes each.
</item 20>

<item 21>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 21>

<item 22>
Clifford the Big Red Dog (TV series)
The TV series takes place in the fictional island of Birdwell Island, where Clifford lives. The name is inspired by Norman Bridwell, the author of the books,
but is spelled different. It is in Vermont.
</item 22>

<item 23>
A Series of Unfortunate Events (TV series)
Presley Smith as Sunny Baudelaire, the infant child of the Baudelaires with unnaturally strong teeth. Tara Strong provides Sunny's babbling sound effects, the
meaning of which is often translated in subtitles.
</item 23>

<item 24>
Arbor Creek, Saskatoon
Arbor Creek is a primarily residential neighbourhood located in northeast Saskatoon, Saskatchewan, Canada. It is mostly made up of low-density single detached
dwellings. As of 2006, the area is home to 4,654 residents. The neighbourhood is considered a high-income area, with an average family income of $99,631, an
average dwelling value of $327,262 and a home ownership rate of 92.5%.
</item 24>

<item 25>
SPYDER
The SPYDER (Surface-to-air PYthon and DERby) is an Israeli short and medium range mobile air defence system developed by Rafael Advanced Defense Systems with
assistance from Israel Aerospace Industries (IAI). Rafael is the prime contractor and IAI is the major subcontractor for the SPYDER program. This system
achieved a notable milestone in 2005 when missiles were fired against test targets in Shdema, Israel and scored direct hits. Since then, it has been showcased
in multiple military exhibitions throughout the world.
</item 25>

<item 26>
Spider-Man (1967 TV series)
Spider - Man is an animated television series in the superhero fiction genre. It was the original animated TV series based on the Spider - Man comic book series
created by writer Stan Lee and designed by artist Steve Ditko, and was jointly produced in Canada (voice acting) and the United States (animation). The first
two seasons aired on the ABC television network, and the third was distributed in syndication. Grantray - Lawrence Animation produced the first season, and
seasons two and three were produced by Krantz Films in New York City. The show starred Paul Soles as Peter Parker (Spider - Man). The series ran from September
9, 1967, to June 14, 1970.
</item 26>

<item 27>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 27>

<item 28>
Randy and Sharon Marsh
Randy Marsh and Sharon Marsh (née Kimble) are fictional characters in the animated television series "South Park". They are the most prominent set of parents on
the show and a middle-class married couple who raise their 10-year-old son Stan and 13-year-old daughter Shelly in the fictional town of South Park, Colorado.
Their first names are derived from the first names of series co-creator Trey Parker's parents, and Parker describes Randy as "the biggest dingbat in the entire
show". According to the season 16 episode "Reverse Cowgirl", the Marsh home address is 260 Avenidas de los Mexicanos.
</item 28>

<item 29>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 29>

<item 30>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 30>

<item 31>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 31>

<item 32>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 32>

<item 33>
Clear Springs, Texas
Clear Springs is a historic settlement in Guadalupe County, Texas, United States. It is part of the San Antonio Metropolitan Statistical Area. It shares its
name with the nearby Clear Springs Air Force Base.
</item 33>

<item 34>
Silversun
Silversun is a science fiction children's television series made in Australia by the Australian Broadcasting Corporation (ABC). The show features the adventures
of the adolescent members of the crew of the "Star Runner," an interstellar spaceship carrying a cargo of 550 cryonically suspended colonists ("cryons") to
their new home, the Silver Sun.
</item 34>

<item 35>
Seaport Centre
Seaport Centre is a high-tech business park located in Redwood City, California, United States, and as of 2007 is one of the largest biotechnology research
complexes in the San Francisco Bay Area.
</item 35>

<item 36>
List of Charlie and the Chocolate Factory characters
Veruca Salt is a greedy, demanding, manipulative and stingy brat. She demands every single thing she wants (and more), the second person to find a Golden
Ticket, the third eliminated from the tour. A selfish, rotten brat who shows her wealthy family no mercy and has absolutely no regard for other people's
property, Veruca frequently pesters her parents to purchase a variety of different objects for her. In the 2005 film, it is revealed that she owns a pony, two
dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster, totalling up to 21 pets. But when she interferes with the
trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars, she is judged as a ``bad nut ''by the squirrels and discarded into
the adjacent 'garbage chute' and her parents follow. All three are later seen leaving the factory`` covered in garbage''. Her nationality was never specified in
Dahl's novel, but she hails from an upper - class family in the United Kingdom in both films.
</item 36>

<item 37>
The Rainbow Fairies
The Rainbow Fairies are a series of fairies that organize the color in Fairyland, in the fictional children's books Rainbow Magic by Daisy Meadows.
</item 37>

<item 38>
Small Soldiers
Small Soldiers is a 1998 American science fiction war film, directed by Joe Dante and starring Kirsten Dunst and Gregory Smith, and the voices of Frank Langella
and Tommy Lee Jones. It revolves around a conflict between two factions of sentient action figures, the Gorgonites and the Commando Elite. When an adolescent
brings the Gorgonites to his home, he and those around him become targeted by the Commando Elite, who are programmed to eliminate the Gorgonites and their
allies. Frank Langella and Tommy Lee Jones who co-star, are the voices of the leaders of the Gorgonites and the Commando Elite, respectively.
</item 38>

<item 39>
Karen Sillas
The daughter of a Greek father and a Swedish mother, Sillas was born in Brooklyn and graduated from the Acting Conservatory of the State University of New York
at Purchase (SUNY Purchase).
</item 39>

<item 40>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 40>

<item 41>
Chocolate with Nuts
``Chocolate with Nuts ''is the 12th episode in the third season, and the 52nd overall episode of American animated television series SpongeBob SquarePants. It
is written by the storyboard directors, Paul Tibbitt and Kaz, alongside Kent Osborne and Merriwether Williams, with Andrew Overtoom serving as animation
director. It was produced in 2001 and aired on Nickelodeon in the United States on June 1, 2002. In this episode, SpongeBob and Patrick become entrepreneurs in
an attempt to live the fancy life.
</item 41>

<item 42>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 42>

<item 43>
Lilla Crawford
Lilla Crawford (born March 28, 2001) is an American actress best known for portraying the title role in the 2012 Broadway revival of Annie. She made her feature
- film debut playing Little Red Riding Hood in the 2014 Disney film Into the Woods. Since 2017, Crawford has voiced the leading character in the Nickelodeon
series Sunny Day.
</item 43>

<item 44>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 44>

<item 45>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 45>

<item 46>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 46>

<item 47>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 47>

<item 48>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 48>

<item 49>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 49>

<item 50>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 50>

<item 51>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 51>

<item 52>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 52>

<item 53>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 53>

<item 54>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 54>

<item 55>
Harris Switch Tower
Harris Switch Tower, also known as HG Tower or Harris Tower, is an interlocking tower in Harrisburg, Pennsylvania in the United States. The tower was built in
1929 by the Pennsylvania Railroad and remained in operation until it was closed in 1991 by Amtrak. Harris was purchased by the local chapter of the National
Railway Historical Society in 1992 and listed on the National Register of Historic Places in 1994.
</item 55>

<item 56>
Miss Spider's Sunny Patch Kids
Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana that premiered on Treehouse TV and Nick Jr. on
March 31, 2003. It was based on David Kirk's book series of the same name and serves as the pilot to the show "Miss Spider's Sunny Patch Friends". Voices
included Brooke Shields, Rick Moranis and Tony Jay. The characters are CGI animated insects and arachnids in a relatively natural setting, but with
anthropomorphic qualities appropriate for a children's story.
</item 56>

<item 57>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 57>

<item 58>
Amblin Entertainment
Amblin Entertainment is an American film production company founded by director and producer Steven Spielberg, and film producers Kathleen Kennedy and Frank
Marshall in 1981. The company's headquarters are located on the backlot of Universal Studios in Universal City, California. The company distributes all of the
films from Amblin Partners under the Amblin Entertainment name.
</item 58>

<item 59>
Melissa & Joey
Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey
Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States
Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart
Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup
Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic
Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) --
August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
</item 59>

<item 60>
Puente Hills Mall
Puente Hills Mall, located in the City of Industry, California, United States, is a major regional shopping center in the San Gabriel Valley region of Los
Angeles County. It is most famous for serving as the filming site for the Twin Pines / Lone Pine Mall for the 1985 movie Back to the Future starring Michael J.
Fox and Christopher Lloyd.
</item 60>

<item 61>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 61>

<item 62>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 62>

<item 63>
Wednesday Addams
In Addams' cartoons, which first appeared in The New Yorker, Wednesday and other members of the family had no names. When the characters were adapted to the
1964 television series, Charles Addams gave her the name ``Wednesday '', based on the well - known nursery rhyme line,`` Wednesday's child is full of woe''. She
is the sister of Pugsley Addams (and, in the movie Addams Family Values, also the sister of Pubert Addams), and she is the only daughter of Gomez and Morticia
Addams.
</item 63>

<item 64>
Ssangnim-dong
The headquarters of South Korean food company CJ Cheil Jedang is located in the CJ Cheiljedang Building near the Dongdaemun History & Culture Park Station.
</item 64>

<item 65>
China Sunergy
China Sunergy () is a Chinese solar cell products manufacturer based in Nanjing, Jiangsu. The company specializes in creating solar cells from silicon wafers.
China Sunergy has a major customer base in China, but also sells their products internationally. On May 17 2007 the company began producing both monocrystalline
and multicrystalline silicon solar cells. In 2012 the annual production of the cells were 1 GW and PV modules 1.2 GW. After listing as a NASDAQ Company in 2007,
in 2013 May 23 China Sunergy opened its first international manufacturing base in Turkey. Turkey factory has the biggest solar cell and module capacity among
both in Turkey and Europe. CSUN currently is the only Chinese solar cells and module manufacturer with a manufacturing base in Europe. Located in Tuzla Free
Trade Zone, Istanbul, CSUN (Turkey) is in progress of building its second factory in Turkey within 2015. CSUN has been recognized as a Tier 1 module supplier by
the Bloomberg New Energy Finance (BENF) PV Module Maker Tiering System on 23 March 2014.
</item 65>

<item 66>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 66>

<item 67>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 67>

<item 68>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 68>

<item 69>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 69>

<item 70>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 70>

<item 71>
Miss Spider's Sunny Patch Friends
Miss Spider's Sunny Patch Friends (sometimes shortened to "Sunny Patch") is a Canadian-British children's television series based on the children's books by
David Kirk. The series originally aired on Teletoon in Canada and Nickelodeon in the United States.
</item 71>

<item 72>
The Thundermans
The series revolves around the Thundermans, a family with superpowers who try to live normal lives in the fictional town of Hiddenville. Phoebe dreams of being
a superhero and using her powers for good, while her twin brother Max wants to be the next big supervillain and use his powers for evil. Parents Hank and Barb
attempt to live normal lives and not use their superpowers - albeit not very successfully - while Nora and Billy enjoy using theirs whenever possible. A former
supervillain named Dr. Colosso has been transmogrified into a rabbit and lives in Max's lair in the basement, offering him advice on becoming a villain.
</item 72>

<item 73>
Nay Aug Park
Nay Aug Park is the largest park in Scranton, Pennsylvania, United States. An amusement park on the site closed in the 1990s, but a small amusement area still
operates near the swimming pool complex. The park also houses the Nay Aug Gorge, the Everhart Museum, and two Olympic-sized swimming pools. At one time it also
had a zoo.
</item 73>

<item 74>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 74>

<item 75>
Castle Rock (TV series)
Castle Rock is an upcoming American psychological horror web television series based on the stories of Stephen King, intertwining characters and themes from the
fictional town of Castle Rock. It is set to premiere in mid-2018 on Hulu.
</item 75>

<item 76>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 76>

<item 77>
Marvel Comics
Marvel counts among its characters such well-known superheroes as Spider-Man, Iron Man, Captain America, Wolverine, Thor, Hulk, Ant-Man, such teams as the
Avengers, the Guardians of the Galaxy, the Fantastic Four, the Inhumans and the X-Men, and antagonists such as Doctor Doom, The Enchantress, Green Goblin,
Ultron, Doctor Octopus, Thanos, Magneto and Loki. Most of Marvel's fictional characters operate in a single reality known as the Marvel Universe, with locations
that mirror real-life cities. Characters such as Spider-Man, the Fantastic Four, the Avengers, Daredevil and Doctor Strange are based in New York City, whereas
the X-Men have historically been based in Salem Center, New York and Hulk's stories often have been set in the American Southwest.
</item 77>

<item 78>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 78>

<item 79>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 79>

<item 80>
Nexo Knights
A 5th season of Nexo knights is set to release on June 21st, 2018. Monstrux will become a digital virus with the sole purpose of infecting Merlock and taking
over the kingdom.
</item 80>

<item 81>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 81>

<item 82>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 82>

<item 83>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 83>

<item 84>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 84>

<item 85>
SModcast Pictures
SModcast Pictures is an American film distribution company and a film and television production company founded by Kevin Smith in 2011. Kevin Smith announced at
the 2011 Sundance Film Festival that he would release his latest movie "Red State" himself under his own distribution company "SModcast Pictures" by touring the
film instead of having a traditional release.
</item 85>

<item 86>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 86>

<item 87>
Gowran Castle
Gowran Castle is located in the centre of Gowran, County Kilkenny, Ireland. The castle is a manor house and was fully restored between 2013 and 2014.
</item 87>

<item 88>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 88>

<item 89>
DinoSquad
DinoSquad is an American animated television series that was produced by DiC Entertainment Corporation and aired on the KEWLopolis block on CBS from November 3,
2007 - September 12, 2009. Reruns of the show used to air in syndication as part of the Cookie Jar Kids Network block. The show ran on Cookie Jar Toons. This
show, along with "Sushi Pack", was one of the last series produced by DiC before the company was acquired by and folded into Cookie Jar. The show was about five
teenagers, each with the power to turn into a respective dinosaur. They use this power to fight the villainous Victor Veloci, who is intent on returning the
world to the age of dinosaurs by turning humans and animals into new mutant dinosaurs and accelerating global warming.
</item 89>

<item 90>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 90>

<item 91>
Peyton List (actress, born 1998)
Peyton Roi List (born April 6, 1998) is an American actress and model. She is known for playing Emma Ross on the Disney Channel comedy series Jessie and its
spinoff Bunk'd, and for playing Holly Hills in the Diary of a Wimpy Kid film series. List appeared in various films and television episodes as a young child and
modeled for tween magazines and companies. In 2011, she joined the cast of Jessie as Emma Ross, the eldest of four siblings that are being cared for by a young
nanny. In 2015, she reprised the role in the spinoff series Bunk'd. She starred in the Disney Channel Original Movie The Swap in 2016.
</item 91>

<item 92>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 92>

<item 93>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 93>

<item 94>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 94>

<item 95>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 95>

<item 96>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 96>

<item 97>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 97>

<item 98>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 98>

<item 99>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 99>

<item 100>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 100>
=== END ITEM id=9126077f1e3b4f8b ===

=== ITEM id=2711e5dec51d537c ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 1.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 1.1: A Japanese fishing village was located near the Long Wharf.
  Fact 1.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 1.3: White Americans were often well-disposed towards the Japanese.
  Fact 1.4: White Americans were often condescending towards the Chinese.
  Fact 1.5: White Americans often viewed the Japanese and Chinese differently.
  Fact 1.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 2: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 2.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 2.1: Sony Music Entertainment is managed and operated by Sony Corporation of America (SCA).
  Fact 2.2: SCA is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 2.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 2.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 2.5: In 1966, the company was reorganized to become CBS Records.
  Fact 2.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 2.7: In 1991, Sony renamed the company SME.
  Fact 2.8: Sony Music Entertainment is the world's second largest recorded music company, after Universal Music Group.
Sentence 3: 19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records. In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the music label for American Idol by UMG's Interscope-Geffen-A&M Records.
  Fact 3.0: 19 Recordings is a recording label owned by 19 Entertainment.
  Fact 3.1: 19 Recordings currently holds the rights to phonographic material recorded by all the contestants.
  Fact 3.2: 19 originally partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings.
  Fact 3.3: BMG distributed the recordings through its labels RCA Records, Arista Records, J Records, and Jive Records.
  Fact 3.4: In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment.
  Fact 3.5: From 2008-2010, Sony Music handled the distribution following its acquisition of BMG.
  Fact 3.6: Sony Music was partnered with American Idol and distributed its music.
  Fact 3.7: In 2010, Sony was replaced as the music label for American Idol by UMG's Interscope-Geffen-A&M Records.

Retrieved items:
<item 1>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 1>

<item 2>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 2>

<item 3>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 3>

<item 4>
Ashkenazi Jews
Bray et al. therefore postulate that these results reflect not the population antiquity but a history of mixing between genetically distinct populations in
Europe. However, it's possible that the relaxation of marriage prescription in the ancestors of Ashkenazim that drove their heterozygosity up, while the
maintenance of the FBD rule in native Middle Easterners have been keeping their heterozygosity values in check. Ashkenazim distinctiveness as found in the Bray
et al. study, therefore, may come from their ethnic endogamy (ethnic inbreeding), which allowed them to "mine" their ancestral gene pool in the context of
relative reproductive isolation from European neighbors, and not from clan endogamy (clan inbreeding). Consequently, their higher diversity compared to Middle
Easterners stems from the latter's marriage practices, not necessarily from the former's admixture with Europeans.
</item 4>

<item 5>
Switzerland
In the 2000s, domestic and international institutions expressed concern about what they perceived as an increase in xenophobia, particularly in some political
campaigns. In reply to one critical report the Federal Council noted that "racism unfortunately is present in Switzerland", but stated that the high proportion
of foreign citizens in the country, as well as the generally unproblematic integration of foreigners", underlined Switzerland's openness.
</item 5>

<item 6>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 6>

<item 7>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 7>

<item 8>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 8>

<item 9>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 9>

<item 10>
Race (human categorization)
Abu el-Haj argues that genomics and the mapping of lineages and clusters liberates "the new racial science from the older one by disentangling ancestry from
culture and capacity."[citation needed] As an example, she refers to recent work by Hammer et al., which aimed to test the claim that present-day Jews are more
closely related to one another than to neighbouring non-Jewish populations. Hammer et al. found that the degree of genetic similarity among Jews shifted
depending on the locus investigated, and suggested that this was the result of natural selection acting on particular loci. They focused on the non-recombining
Y-chromosome to "circumvent some of the complications associated with selection".
</item 10>
=== END ITEM id=2711e5dec51d537c ===
