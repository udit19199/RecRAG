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

=== ITEM id=277f41122a6c437e ===
Gold sentences and facts:
Sentence 0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 0.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 0.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 0.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
Sentence 1: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment. Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the first one in the franchise to be computer-animated.
  Fact 1.0: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film.
  Fact 1.1: Care Bears: Journey to Joke-a-lot was produced by Nelvana Limited.
  Fact 1.2: Care Bears: Journey to Joke-a-lot was released by Lions Gate Home Entertainment.
  Fact 1.3: Care Bears: Journey to Joke-a-lot was directed by Mike Fallows.
  Fact 1.4: Care Bears: Journey to Joke-a-lot was written by Jeffrey Alan Schecter.
  Fact 1.5: Care Bears: Journey to Joke-a-lot was the fourth film to star the Care Bears.
  Fact 1.6: Care Bears: Journey to Joke-a-lot was the first Care Bears film in 17 years.
  Fact 1.7: Care Bears: Journey to Joke-a-lot was the first film in the Care Bears franchise to be computer-animated.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma is also known by the Spanish name meaning 'Hill House'.
  Fact 2.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.2: Casa Loma is now a historic house museum and landmark.
  Fact 2.3: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 2.4: The architect of Casa Loma was E. J. Lennox.
  Fact 2.5: E. J. Lennox designed several other city landmarks.
  Fact 2.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Jaʿār
Jaar (Arabic: جعار "Jaʿār") is a small town and capital of Khanfir District in south-western Yemen. One of the largest settlements in the Abyan Governorate, it
is located in the south of the Abyan Governorate to the north of Al Kawd and the regional capital of Zinjibar. The town is located about 2 kilometres east of
the right bank of the Wadi Bana.
</item 1>

<item 2>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 2>

<item 3>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 3>

<item 4>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory Theatrical release poster Directed by Tim Burton Produced by Brad Grey Richard D. Zanuck Screenplay by John August Based on
Charlie and the Chocolate Factory by Roald Dahl Starring Johnny Depp Freddie Highmore David Kelly Helena Bonham Carter Noah Taylor Missi Pyle James Fox Deep Roy
Christopher Lee Narrated by Geoffrey Holder Music by Danny Elfman Cinematography Philippe Rousselot Edited by Chris Lebenzon Production companies The Zanuck
Company Plan B Entertainment Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date July 10, 2005 (2005 - 07 - 10) (Grauman's Chinese
Theatre) July 15, 2005 (2005 - 07 - 15) (United States) July 29, 2005 (2005 - 07 - 29) (United Kingdom) Running time 115 minutes Country United States United
Kingdom Language English Budget $150 million Box office $475 million
</item 4>

<item 5>
James A. Farley Building
The James A. Farley Building is the main United States Postal Service building in New York City. It is located in Midtown Manhattan and was built along with the
original Pennsylvania Station in 1912. The building is famous for bearing the United States Postal Service creed: "Neither snow nor rain nor heat nor gloom of
night stays these couriers from the swift completion of their appointed rounds."
</item 5>

<item 6>
The Dukes of Hazzard (film)
Cousins Bo (Seann William Scott), Luke (Johnny Knoxville), and Daisy Duke (Jessica Simpson) run a moonshine business for their Uncle Jesse (Willie Nelson) in
Hazzard County, Georgia. The cousins' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the ``General Lee
''. Along the way, the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg, widely known as`` Boss Hogg'' (Burt Reynolds), and his
willing but dimwitted henchman, Sheriff Rosco P. Coltrane (M.C. Gainey).
</item 6>

<item 7>
Thundering Caravans
Thundering Caravans is a 1952 American western film directed by Harry Keller and starring Allan Lane, Mona Knox and Eddy Waller.
</item 7>

<item 8>
Puppy Dog Pals
Frank Exposition (voiced by Leslie David Baker) is a man who is usually seen vacationing with his wife during Bingo and Rolly's missions. In ``A Pyramid Scheme
''he gets tangled in ribbons, which leads to Bingo and Rolly mistaking him for a mummy.
</item 8>

<item 9>
The Jade Pussycat
The Jade Pussycat is a 1977 pornographic film starring John Holmes. The plot of the film focuses on the search for a priceless jade carving from 13th century
China known as "The Jade Pussycat". The character of "Johnny Wadd" is sent to find the Jade Pussycat and find the thieves who stole the item from a museum in
Japan. During the search, Mr. Wadd is met by many lustful women. The film is set mainly in San Francisco's Chinatown.
</item 9>

<item 10>
Jolly, Texas
Jolly is a city in Clay County, Texas, United States. It is part of the Wichita Falls, Texas Metropolitan Statistical Area. The population was 172 at the 2010
census.
</item 10>

<item 11>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 11>

<item 12>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 12>

<item 13>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 13>

<item 14>
Gilbert House (Worthington, Ohio)
The Gilbert House is a small historic residence in the city of Worthington, Ohio, United States. Constructed in the 1820s and later moved to the present
location, it has been named a historic site.
</item 14>

<item 15>
The Dukes of Hazzard
The Dukes of Hazzard Genre Action / Adventure Family Comedy - drama Created by Gy Waldron and Jerry Rushing Starring Tom Wopat John Schneider Catherine Bach
Denver Pyle Rick Hurst Sonny Shroyer Ben Jones James Best Sorrell Booke Waylon Jennings Byron Cherry Christopher Mayer Narrated by Waylon Jennings Opening theme
``Good Ol 'Boys ''performed by Waylon Jennings Country of origin United States Original language (s) English No. of seasons 7 No. of episodes 147 (list of
episodes) Production Camera setup Single - camera Running time 45 -- 49 minutes Production company (s) Paul R. Picard Productions and Piggy Productions, Inc.
(season 1) Lou Step Productions (seasons 2 -- 7) Warner Bros. Television Distributor Warner Bros. Television Distribution Release Original network CBS Audio
format Mono Original release January 26, 1979 (1979 - 01 - 26) -- February 8, 1985 (1985 - 02 - 08) Chronology Followed by The Dukes The Dukes of Hazzard:
Reunion!
</item 15>

<item 16>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 16>

<item 17>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 17>

<item 18>
The Road to El Dorado
The Road to El Dorado is a 2000 American animated adventure musical fantasy comedy film produced by DreamWorks Animation. It was directed by Eric ``Bibo
''Bergeron and Don Paul; Will Finn and David Silverman directed additional sequences. The film stars Kevin Kline, Kenneth Branagh, Armand Assante, Jim Cummings,
Edward James Olmos, Tobin Bell and Rosie Perez. The soundtrack features songs by Elton John and Tim Rice (the Oscar winning songwriting team of Disney's The
Lion King), as well as composers Hans Zimmer and John Powell.
</item 18>

<item 19>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 19>

<item 20>
Golden Nugget Atlantic City
Golden Nugget Atlantic City Location Atlantic City, New Jersey Address 1 Castle Boulevard Opening date June 19, 1985; 32 years ago (June 19, 1985) Theme Gold
Rush No. of rooms 728 Total gaming space 74,252 sq ft (6,898.2 m) Signature attractions Farley State Marina The Deck Notable restaurants Chart House Lillie's
Asian Cuisine Vic & Anthony's Casino type Land Owner Landry's, Inc. Previous names Trump's Castle Trump Marina Renovated in 1997, 2006, 2011 Website
www.goldennugget.com/atlantic city
</item 20>

<item 21>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 21>

<item 22>
Care Bears: Journey to Joke-a-lot
Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment.
Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the
first one in the franchise to be computer-animated.
</item 22>

<item 23>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 23>

<item 24>
Jolly Jack Creek
Jolly Jack Creek is a creek located in British Columbia. The creek flows south into Boundary Creek. This creek was named after local prospector Jolly Jack
Thornton who was the second white settler in the district. This creek is also called "Jolly Creek".
</item 24>

<item 25>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 25>

<item 26>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 26>

<item 27>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 27>

<item 28>
Under Two Jags
Under Two Jags is a 1923 American silent comedy film featuring Stan Laurel. The title spoofs the film "Under Two Flags" (1922).
</item 28>

<item 29>
Stanley Theater (Jersey City, New Jersey)
In 1983, the building was purchased by the Watch Tower Society for use as a convention and assembly hall for Jehovah's Witnesses. Thousands of Witness
volunteers worked over a nine - month period to renovate the theater. Beginning in October 2012, the theater underwent further renovation by over 2,000 Witness
volunteers from across the United States.
</item 29>

<item 30>
A Little Journey
A Little Journey was a 1927 American comedy film featuring Harry Carey. No prints are thought to survive of this film. It is therefore considered lost.
</item 30>

<item 31>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 31>

<item 32>
Heap Big Chief
Heap Big Chief is a 1919 American short comedy film featuring Harold Lloyd. Previously thought to be a lost film, a print was located at the Cinema Museum in
London in 2018, and the recovered film was first shown to audiences on the second day of the Silent Laughter Weekend on 28 April 2019.
</item 32>

<item 33>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 33>

<item 34>
Johnson Village, Colorado
Johnson Village is a small unincorporated community and census-designated place located in central Chaffee County, Colorado, in the United States. As of the
2010 census it had a population of 246.
</item 34>

<item 35>
Clifford the Big Red Dog (TV series)
The TV series takes place in the fictional island of Birdwell Island, where Clifford lives. The name is inspired by Norman Bridwell, the author of the books,
but is spelled different. It is in Vermont.
</item 35>

<item 36>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 36>

<item 37>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 37>

<item 38>
The Boss Baby
The Boss Baby is a 2017 American computer - animated adventure comedy film loosely based on the 2010 picture book of the same name written and illustrated by
Marla Frazee and produced by DreamWorks Animation. It was directed by Tom McGrath and written by Michael McCullers, and stars the voices of Alec Baldwin as the
title character, along with Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war
between babies and puppies.
</item 38>

<item 39>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 39>

<item 40>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 40>

<item 41>
Disney Parks, Experiences and Products
Disney Parks, Experiences and Products, Inc., formerly Walt Disney Parks and Resorts Worldwide, Inc. and informally known as Disney Parks, is one of The Walt
Disney Company's four major business segments and a subsidiary. It was founded in 1971, following the opening of Magic Kingdom at Walt Disney World Resort in
Bay Lake, Florida just outside of Orlando, Florida.
</item 41>

<item 42>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 42>

<item 43>
Ssangnim-dong
The headquarters of South Korean food company CJ Cheil Jedang is located in the CJ Cheiljedang Building near the Dongdaemun History & Culture Park Station.
</item 43>

<item 44>
Build-A-Bear Workshop
Build - A-Bear Workshop was founded by Maxine Clark in 1997, with its first store in the Saint Louis Galleria. By 2010, the store had sold over 50 million bears
and had over 400 stores in operation worldwide in Australia, Bahrain, Canada, Denmark, Germany, Ireland, Japan, Kuwait, Mexico, Norway, Qatar, Singapore, South
Africa, Sweden, Thailand, Turkey, the United Arab Emirates, and the United Kingdom. The chain also originally had at least one store in Brazil and one in Oman,
but both have since closed for reasons undisclosed.
</item 44>

<item 45>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 45>

<item 46>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 46>

<item 47>
Arna Selznick
Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called
Dancingmonkeys with her husband/partner John van Bruggen.
</item 47>

<item 48>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 48>

<item 49>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 49>

<item 50>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 50>

<item 51>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 51>

<item 52>
Puente Hills Mall
Puente Hills Mall, located in the City of Industry, California, United States, is a major regional shopping center in the San Gabriel Valley region of Los
Angeles County. It is most famous for serving as the filming site for the Twin Pines / Lone Pine Mall for the 1985 movie Back to the Future starring Michael J.
Fox and Christopher Lloyd.
</item 52>

<item 53>
Arnaud Joyet
Arnaud Joyet (born 3 April 1974) is a French singer, musician, comedian and theatre director. He plays Stan in the series "Hero Corp".
</item 53>

<item 54>
Nay Aug Park
Nay Aug Park is the largest park in Scranton, Pennsylvania, United States. An amusement park on the site closed in the 1990s, but a small amusement area still
operates near the swimming pool complex. The park also houses the Nay Aug Gorge, the Everhart Museum, and two Olympic-sized swimming pools. At one time it also
had a zoo.
</item 54>

<item 55>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 55>

<item 56>
Gowran Castle
Gowran Castle is located in the centre of Gowran, County Kilkenny, Ireland. The castle is a manor house and was fully restored between 2013 and 2014.
</item 56>

<item 57>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 57>

<item 58>
Paddington (film)
Paddington is a 2014 live - action animated comedy film written and directed by Paul King from a story by King and Hamish McColl and produced by David Heyman.
Based on the stories of the character Paddington Bear created by Michael Bond, the film stars Ben Whishaw as the voice of the title character, with Hugh
Bonneville, Sally Hawkins, Julie Walters, Jim Broadbent, Peter Capaldi, and Nicole Kidman in live - action roles. The film tells the story of the eponymous
character Paddington, an anthropomorphic bear who migrates from the jungles of Peru to the streets of London, where he is adopted by the Brown family. Kidman
plays the role of a taxidermist, who attempts to add him to her collection.
</item 58>

<item 59>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 59>

<item 60>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 60>

<item 61>
DinoSquad
DinoSquad is an American animated television series that was produced by DiC Entertainment Corporation and aired on the KEWLopolis block on CBS from November 3,
2007 - September 12, 2009. Reruns of the show used to air in syndication as part of the Cookie Jar Kids Network block. The show ran on Cookie Jar Toons. This
show, along with "Sushi Pack", was one of the last series produced by DiC before the company was acquired by and folded into Cookie Jar. The show was about five
teenagers, each with the power to turn into a respective dinosaur. They use this power to fight the villainous Victor Veloci, who is intent on returning the
world to the age of dinosaurs by turning humans and animals into new mutant dinosaurs and accelerating global warming.
</item 61>

<item 62>
Exit 57
Exit 57 is a 30-minute sketch comedy series that aired on the American television channel Comedy Central from 1995 to 1996; its cast was composed of comedians
Amy Sedaris, Paul Dinello, Stephen Colbert, Jodi Lennon, and Mitch Rouse, all of whom had previously studied improv at The Second City in Chicago. In 1999
Sedaris, Dinello, Colbert and Rouse would also create the Comedy Central show "Strangers with Candy".
</item 62>

<item 63>
Old Mother Riley's Circus
Old Mother Riley's Circus is a 1941 British comedy film directed by Thomas Bentley and starring Arthur Lucan, Kitty McShane and John Longden. Old Mother Riley
takes over a struggling circus and makes a huge success of it. The trade ad poster proclaims, "A LAUGH - A YELL - A ROAR - A LUCANQUAKE!" The film was made at
the Rock Studios in Elstree by British National Films. It was the final film by Bentley, who had been a leading British director during the silent era and early
sound era.
</item 63>

<item 64>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 64>

<item 65>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 65>

<item 66>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 66>

<item 67>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 67>

<item 68>
Jolly Jack's Lost Mine
Jolly Jack's Lost Mine is a legend about a hidden placer mine supposed to be located in the Boundary Country of British Columbia. The mine has been written
about by local historians and various magazines. Many have searched for the lost placer mine of Jolly Jack. It is a local legend in the Boundary Country.
</item 68>

<item 69>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 69>

<item 70>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 70>

<item 71>
The Dukes of Hazzard
The Dukes of Hazzard follows the adventures of ``The Duke Boys, ''cousins Bo Duke (John Schneider) and Luke Duke (Tom Wopat) (including Coy and Vance Duke for
most of season 5), who live on a family farm in fictional Hazzard County, Georgia, with their attractive female cousin Daisy (Catherine Bach) and their wise old
Uncle Jesse (Denver Pyle). The Duke boys race around in their customized 1969 Dodge Charger stock car, dubbed (The) General Lee, evading crooked and corrupt
county commissioner Boss Hogg (Sorrell Booke) and his bumbling and corrupt Sheriff Rosco P. Coltrane (James Best) along with his deputy (s), and always managing
to get caught in the middle of the various escapades and incidents that often occur in the area. Bo and Luke had previously been sentenced to probation for
illegal transportation of moonshine; their Uncle Jesse made a plea bargain with the U.S. Government to refrain from distilling moonshine in exchange for Bo and
Luke's freedom.
</item 71>

<item 72>
Aces Go Places 3
Aces Go Places 3 () is a 1984 Hong Kong action comedy film directed by Tsui Hark as a sequel to the 1983 film "Aces Go Places 2". The film starts in Paris,
where King Kong (Sam Hui) is kidnapped by a British secret agent (Jean Marchent) whose mission is to retrieve one of the Crown Jewels which has been stolen and
is located in a Hong Kong Police Headquarters vault.
</item 72>

<item 73>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 73>

<item 74>
Boohbah
Boohbah is a British children's television programme created by Anne Wood. It premiered on 14 April 2003 on ITV in the United Kingdom, followed by its Nick Jr.
UK premiere on 30 September 2003. It aired in the United States on PBS Kids. The series is produced by Ragdoll Productions.
</item 74>

<item 75>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 75>

<item 76>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 76>

<item 77>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 77>

<item 78>
The Boss Baby
The Boss Baby is a 2017 American computer - animated comedy film loosely based on the 2010 picture book of the same name by Marla Frazee and produced by
DreamWorks Animation. Directed by Tom McGrath and written by Michael McCullers, the film stars the voices of Alec Baldwin as the title character, along with
Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war for adults' love between
babies and puppies.
</item 78>

<item 79>
List of The Cleveland Show characters
Cleveland Brown (voiced by Mike Henry) is the protagonist of the series. He is a heavy - set African - American male who is very polite to everyone and has a
unique laugh. He was formerly one of Peter Griffin's best friends in Family Guy and also owned and ran a deli. In ``Pilot ''he moves to the town of Stoolbend,
Virginia to show his son where he grew up (even though Cleveland was in love with Donna but they were only friends and she did not know it). Eventually
re-sparking his relationship with her, they get married and he and his son move in with her and her two children. Cleveland is usually depicted as exceedingly
gentle and patient, and it is only on rare occasions that he has been known to lose his temper and resort to violence. However, Cleveland gets visibly annoyed
with racist behavior, which sometimes is justified. He often acts as the voice of caution when other characters hatch harebrained schemes. Cleveland's speech is
slow and almost elongated in Family Guy, but in The Cleveland Show his voice has a wide variety. Various flashbacks give conflicting histories of his speech
patterns.
</item 79>

<item 80>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 80>

<item 81>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 81>

<item 82>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 82>

<item 83>
Joliet Union Station
Train service to Joliet was begun by the Chicago and Rock Island Railroad, a predecessor of the Rock Island Line, in 1852. Joliet Union Station was designed by
architect Jarvis Hunt in the Beaux Arts Classical style, and was built in 1912. The City of Joliet owns two thirds of the station and Metra owns the other
third. The former waiting room has been converted to a banquet hall that can hold 350 guests.
</item 83>

<item 84>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 84>

<item 85>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 85>

<item 86>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 86>

<item 87>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 87>

<item 88>
The Adventures of Milo and Otis
The film opens in 1986 on Nippon Farm with a mother cat named Moth Ari who has given birth to kittens. One of the kittens is named Milo (``Chatran ''(チャトラン,
Chatoran) in the Japanese version), and has a habit of being too curious and getting himself into trouble. He finds a pug - nosed pug puppy named Otis (``
Poosky'' (プー助, Pūsuke) in the Japanese version), and they soon become friends. When Milo is playing inside a box floating in the river, he accidentally drifts
downstream. Otis runs after Milo. Milo goes on many adventures, escaping one incident after another.
</item 88>

<item 89>
The Cracker Factory
The Cracker Factory is an American television movie directed by Burt Brinckerhoff. The teleplay by Richard Shapiro is based on the best-selling 1977 novel by
Joyce Rebeta-Burditt. The film was broadcast by ABC on March 16, 1979.
</item 89>

<item 90>
Packy and Marlon
Packy & Marlon is an educational platform video game developed by WaveQuest and published by Raya Systems for the Super Nintendo Entertainment System. It was
designed to improve self-care behavior in children with Diabetes mellitus type 1. The game achieved some success with treatment groups. It is a part of
educational video game series from Raya that includes "Captain Novolin", "" and "Bronkie the Bronchiasaurus".
</item 90>

<item 91>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 91>

<item 92>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007. The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions. The film is loosely based on
characters from the children's book "A Day with Wilbur Robinson", by William Joyce. The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom
Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett. It was the first film released after then-Pixar executive John Lasseter
became chief creative officer of Walt Disney Animation Studios.
</item 92>

<item 93>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 93>

<item 94>
Near the Rainbow's End
Near the Rainbow's End is a 1930 American western directed by J. P. McGowan for Tiffany Productions. The film stars Bob Steele in his talking picture debut as a
singing cowboy, Lafe McKee and Al Ferguson and was commercially released in the United States on 10 June 1930.
</item 94>

<item 95>
Block Drug
Block Drug Company was a pharmaceutical company based in Jersey City, New Jersey, United States, that specialized in dental care products. Its most popular
products included Polident denture cleanser, Poli-Grip denture adhesive, Dentu-Creme denture toothpaste, Nytol sleeping pill, Tegrin medicated shampoo for
psoriasis, Lava hand soaps (acquired from Procter & Gamble), Beano and Phazyme anti-gas products, Balmex diaper rash ointments, and Sensodyne desensitizing
toothpaste.
</item 95>

<item 96>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 96>

<item 97>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 97>

<item 98>
Talking Tom and Friends (TV series)
Talking Tom and Friends is an animated web series by Outfit7 Limited, based on the media franchise of the same name. The show is produced by the Austrian
animation - studio 'arx anima'. It was released on YouTube in 2015. Turner Broadcasting System Europe have acquired the UK television rights to Talking Tom and
Friends, and the show premiered on Boomerang UK on 5 September 2016 and on POP UK in March 2018. The second season aired on 15 June 2017, and the third season
began airing on 10 May 2018.
</item 98>

<item 99>
Jareb Dauplaise
Jareb Dauplaise (born March 18, 1979) is an American actor. He played Wayne in "The Suite Life of Zack & Cody". He has also appeared in a commercial for the
restaurant El Pollo Loco. Dauplaise stars in the film "The Prankster", playing Blotto.
</item 99>

<item 100>
Miss Spider's Sunny Patch Kids
Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana that premiered on Treehouse TV and Nick Jr. on
March 31, 2003. It was based on David Kirk's book series of the same name and serves as the pilot to the show "Miss Spider's Sunny Patch Friends". Voices
included Brooke Shields, Rick Moranis and Tony Jay. The characters are CGI animated insects and arachnids in a relatively natural setting, but with
anthropomorphic qualities appropriate for a children's story.
</item 100>
=== END ITEM id=277f41122a6c437e ===

=== ITEM id=7642d6129959a122 ===
Gold sentences and facts:
Sentence 0: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 0.0: Archaeological discovery shows that "Nanjing Man" lived more than 500 thousand years ago.
  Fact 0.1: A kind of wine vessel called Zun was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 0.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 0.3: According to some historians, based on discoveries in Taowu and Hushu culture, Taibo's first stop was in the Nanjing area.
  Fact 0.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC.
  Fact 0.5: In 473 BC, the State of Yue conquered Wu.
  Fact 0.6: In 473 BC, the State of Yue constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate.
  Fact 0.7: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing.
  Fact 0.8: Jinling Yi was renamed Moling (秣陵) during the reign of Qin Shi Huang.
  Fact 0.9: Since then, the city has experienced destruction and renewal many times.
  Fact 0.10: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 0.11: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 0.12: Nanjing was later the capital city of Danyang Prefecture.
  Fact 0.13: Nanjing had been the capital city of Yangzhou for about 400 years, from the late Han to the early Tang.
Sentence 1: Nanjing has some of the oldest and finest museums in China. Nanjing Museum, formerly known as National Central Museum during ROC period, is the first modern museum and remains as one of the leading museums in China having 400,000 items in its permanent collection,. The museum is notable for enormous collections of Ming and Qing imperial porcelain, which is among the largest in the world. Other museums include the City Museum of Nanjing in the Chaotian Palace, the Oriental Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum, Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum, Nanjing Riverstones Museum, and other museums and memorials such Zheng He Memorial, Jinling Four Modern Calligraphers Memorial.
  Fact 1.0: Nanjing has some of the oldest and finest museums in China.
  Fact 1.1: The Nanjing Museum was formerly known as the National Central Museum during the ROC period.
  Fact 1.2: The Nanjing Museum is the first modern museum in China and remains one of its leading museums.
  Fact 1.3: The Nanjing Museum has 400,000 items in its permanent collection.
  Fact 1.4: The Nanjing Museum is notable for enormous collections of Ming and Qing imperial porcelain, which is among the largest in the world.
  Fact 1.5: Other museums in Nanjing include the City Museum of Nanjing in the Chaotian Palace, the Oriental Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum, Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum and Nanjing Riverstones Museum.
  Fact 1.6: Other memorials in Nanjing include the Zheng He Memorial and the Jinling Four Modern Calligraphers Memorial.
Sentence 2: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
  Fact 2.0: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China.
  Fact 2.1: Yaxing Coach is a subsidiary of Jiangsu Yaxing.
  Fact 2.2: Jiangsu Yaxing was founded in 1998.
  Fact 2.3: Buses are produced under the "Yaxing", "Yangtse（Yangzlv）" and, more recently, Asiastar brands.

Retrieved items:
<item 1>
Yaxing Coach
Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was
founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
</item 1>

<item 2>
Nanjing
Nanjing has some of the oldest and finest museums in China. Nanjing Museum, formerly known as National Central Museum during ROC period, is the first modern
museum and remains as one of the leading museums in China having 400,000 items in its permanent collection,. The museum is notable for enormous collections of
Ming and Qing imperial porcelain, which is among the largest in the world. Other museums include the City Museum of Nanjing in the Chaotian Palace, the Oriental
Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum,
Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing
Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum, Nanjing Riverstones Museum, and other museums and memorials such Zheng
He Memorial, Jinling Four Modern Calligraphers Memorial.
</item 2>

<item 3>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 3>

<item 4>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 4>

<item 5>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 5>

<item 6>
Nanjing
Nanjing has a number of other names, and some historical names are now used as names of districts of the city, and among them there is the name Jiangning (江寧),
whose former character Jiang (江, River) is the former part of the name Jiangsu and latter character Ning (寧, simplified form 宁, Peace) is the short name of
Nanjing. When being the capital of a state, for instance, ROC, Jing (京) is adopted as the abbreviation of Nanjing. Although as a city located in southern part
of China becoming Chinese national capital as early as in Jin dynasty, the name Nanjing was designated to the city in Ming dynasty, about a thousand years
later. Nanjing is particularly known as Jinling (金陵, literally meaning Gold Mountain) and the old name has been used since the Warring States Period in Zhou
Dynasty.
</item 6>

<item 7>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 7>

<item 8>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 8>

<item 9>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 9>

<item 10>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 10>
=== END ITEM id=7642d6129959a122 ===
