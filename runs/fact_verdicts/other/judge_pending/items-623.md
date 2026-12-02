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

=== ITEM id=b2010be0e48cd15b ===
Gold sentences and facts:
Sentence 0: The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes ) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman , Jr . Irving Lippman Camera setup Single - camera Running time 25 minutes Production company ( s ) Screen Gems Television ( 1970 -- 1974 ) Distributor Columbia Pictures Television ( 1974 -- 84 ; 1989 -- 96 ) DFS Program Exchange ( 1984 -- 87 ) The Program Exchange ( 1987 -- 89 ) Columbia TriStar Television ( 1996 -- 2002 ) Sony Pictures Television ( 2002 -- present ) Release Original network ABC Audio format Monaural Original release September 25 , 1970 ( 1970 - 09 - 25 ) -- March 23 , 1974 ( 1974 - 03 - 23 ) Chronology Related shows Getting Together Goober and the Ghost Chasers Partridge Family 2200 A.D.
  Fact 0.0: The Partridge Family is a musical sitcom
  Fact 0.1: The Partridge Family was created by Bernard Slade
  Fact 0.2: The Partridge Family starred Shirley Jones
  Fact 0.3: The Partridge Family starred David Cassidy
  Fact 0.4: The Partridge Family starred Danny Bonaduce
  Fact 0.5: The Partridge Family starred Susan Dey
  Fact 0.6: The Partridge Family starred Suzanne Crough
  Fact 0.7: The Partridge Family starred Jeremy Gelbwaks
  Fact 0.8: The Partridge Family starred Dave Madden
  Fact 0.9: The Partridge Family starred Brian Forster
  Fact 0.10: The Partridge Family's theme music composers were Diane Hilderbrand, Danny Janssen and Wes Farrell
  Fact 0.11: The Partridge Family's opening theme was 'When We're Singin'' (1970-71)
  Fact 0.12: The Partridge Family's opening theme was 'C'mon, Get Happy' (1971-74)
  Fact 0.13: The Partridge Family's composers were George Duning, Benny Golson, Warren Barker, Hugo Montenegro and Shorty Rogers
  Fact 0.14: The Partridge Family is from the United States
  Fact 0.15: The Partridge Family's original language is English
  Fact 0.16: The Partridge Family has 96 episodes
  Fact 0.17: The Partridge Family's executive producer was Bob Claver
  Fact 0.18: The Partridge Family's producers were William Bickley, Paul Junger Witt, Dale McRaven, Larry Rosen and Mel Swope
  Fact 0.19: The Partridge Family's cinematography was by Fred Jackman, Jr. and Irving Lippman
  Fact 0.20: The Partridge Family uses a single-camera setup
  Fact 0.21: The Partridge Family has a running time of 25 minutes
  Fact 0.22: The Partridge Family was produced by Screen Gems Television (1970-1974)
  Fact 0.23: The Partridge Family was distributed by Columbia Pictures Television (1974-84; 1989-96)
  Fact 0.24: The Partridge Family was distributed by DFS Program Exchange (1984-87)
  Fact 0.25: The Partridge Family was distributed by The Program Exchange (1987-89)
  Fact 0.26: The Partridge Family was distributed by Columbia TriStar Television (1996-2002)
  Fact 0.27: The Partridge Family was distributed by Sony Pictures Television (2002-present)
  Fact 0.28: The Partridge Family aired originally on ABC
  Fact 0.29: The Partridge Family has a monaural audio format
  Fact 0.30: The Partridge Family originally aired from September 25, 1970 to March 23, 1974
  Fact 0.31: Related shows include Getting Together
  Fact 0.32: Related shows include Goober and the Ghost Chasers
  Fact 0.33: Related shows include Partridge Family 2200 A.D.

Retrieved items:
<item 1>
The Partridge Family
( hide ) The Partridge Family David Cassidy Shirley Jones Danny Bonaduce Susan Dey Jeremy Gelbwaks Brian Forster Suzanne Crough Dave Madden Studio albums The
Partridge Family Album Up to Date Sound Magazine A Partridge Family Christmas Card Shopping Bag The Partridge Family Notebook Crossword Puzzle Bulletin Board
Other albums At Home with Their Greatest Hits The World of the Partridge Family Greatest Hits The Definitive Collection Come On Get Happy ! : The Very Best of
The Partridge Family Singles `` I Think I Love You '' `` Does n't Somebody Want to Be Wanted '' `` I 'll Meet You Halfway '' `` I Woke Up in Love This Morning
'' `` It 's One of Those Nights ( Yes Love ) '' `` Breaking Up Is Hard to Do '' `` Looking Through the Eyes of Love '' Related articles List of The Partridge
Family episodes The Partridge Family discography David Cassidy discography Wes Farrell Goober and the Ghost Chasers Partridge Family 2200 A.D. MusicBrainz :
3376b487 - 95b4 - 42e6 - b7f4 - 71cffffcad97 Retrieved from `` https://en.wikipedia.org/w/index.
</item 1>

<item 2>
The Partridge Family
Jump up ^ `` TSORT Song Artist 592 -- The Partridge Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ `` TSORT Album Artist 994 -- The Partridge
Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ Whitburn , Joel ( 2004 ) . Christmas in the Charts ( 1920 -- 2004 ) . Wisconsin : Record Research
Inc. p. 179 . ISBN 0 - 89820 - 161 - 6 . Jump up ^ Parry , Wayne ( April 10 , 2011 ) . David Cassidy , Danny Bonaduce play Partridge song . Associated Press .
Retrieved 2011 - 04 - 10 . Jump up ^ Coopee , Todd . `` The Partridge Family Game '' . ToyTales.ca . Jump up ^ Shirley , Ian ( 2005 ) . Can Rock & Roll Save the
World ? : An Illustrated History of Music and Comics . SAF Publishing Ltd. p. 88 - 89 .
</item 2>

<item 3>
The Partridge Family
The company promoted the show by releasing a series of albums featuring the family band , though David Cassidy and Shirley Jones , who sang background , were
the only cast members who were actually featured on the recordings . As the show and other associated merchandising soared , David Cassidy became a teen idol .
The producers signed Cassidy as a solo act as well . Cassidy began touring with his own group of musicians , performing Partridge songs as well as hits from his
own albums , to thousands of screaming teenagers in major stadiums across the USA , UK , Europe , Japan and Australia . The Partridge Family 's biggest hit came
in 1970 with the song `` I Think I Love You '' , written by Tony Romeo ( who had previously written several of the Cowsills ' hits ) , peaked at Number 1 on the
Billboard charts in December of that year . It sold over five million copies , outselling the Beatles ' `` Let It Be '' , was awarded a gold disc , and made the
group the third fictional artist to have a No. 1 hit ( after The Chipmunks and The Archies ) .
</item 3>

<item 4>
The excerpt lists sources about *The Partridge Family*, including interviews and the pilot, contemporary press coverage, Antenna TV schedules and reruns, chart
and record-sales references, a 2011 performance by David Cassidy and Danny Bonaduce, and books on the show’s music, game, and comics. Sources span 1971–2017.
</item 4>

<item 5>
The Partridge Family
The shows often contrast suburban life with the adventures of a show - business family on the road . After the first season , more of the show 's action takes
place in their hometown than on tour . History ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) ( Learn how and when to remove this template message ) Created
for television by Bernard Slade , the series ' executive producer was Bob Claver . The show was inspired by and loosely based on The Cowsills , a family pop
music group that was famous in the late 1960s . In the show 's early development , the Cowsill children were considered by the producers , but because the
Cowsills were not trained actors and were too old for the roles as scripted , Slade and Claver abandoned that idea . Shirley Jones had already been signed as
mother Shirley Partridge and star of the show . The pilot was filmed in December 1969 . This unaired pilot differs from the pilot broadcast in 1970 .
</item 5>

<item 6>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 6>

<item 7>
*The Partridge Family* was an American musical sitcom created by Bernard Slade, with 96 episodes across an unspecified number of seasons. It starred Shirley
Jones, David Cassidy, Danny Bonaduce, Susan Dey, Suzanne Crough, Jeremy Gelbwaks, Dave Madden, and Brian Forster. Its opening themes were “When We’re Singin’”
(1970–71) and “C’mon, Get Happy” (1971–74). Bob Claver was executive
</item 7>

<item 8>
The Partridge Family
The Partridge Family - wikipedia The Partridge Family Jump to : navigation , search The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring
Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny
Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson
Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes
) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman
, Jr .
</item 8>

<item 9>
*The Partridge Family* used two theme songs. Season 1 featured “When We’re Singin’,” whose lyrics describe the family helping their mother by making music, with
Danny getting Reuben to sell their song. In later seasons, it was replaced by “C’mon Get Happy.” Under Farrell’s direction, the new song used the original tune
with revised lyrics, including a verse about traveling together and spreading love.
</item 9>

<item 10>
*The Partridge Family* aired on ABC from September 25, 1970, to March 23, 1974, and later entered syndication. Loosely inspired by real-life band the Cowsills,
the series ranked No. 78 in the 1973–74 season. It later aired on Nick at Nite, Fox Family, Ion, Hallmark, Antenna TV, and FETV. The cast reunited in 1977 and
on several 199
</item 10>

<item 11>
The Partridge Family
L-R : Shirley Jones , Jeremy Gelbwaks , Suzanne Crough , Susan Dey , Danny Bonaduce and David Cassidy In the pilot episode , a group of musical siblings in the
fictitious city of San Pueblo , California ( said to be `` 40 miles from Napa County '' in episode 24 , A Partridge By Any Other Name ) convinces their widowed
mother , bank teller Shirley Partridge , to help them out by singing as they record a pop song in their garage . Through the efforts of precocious 10 - year -
old Danny they find a manager , Reuben Kincaid , who helps make the song a Top 40 hit . After more persuading , Shirley agrees that the family can go on tour .
They acquire an old school bus , a 1957 Chevrolet Series 6800 Superior , for touring , paint it with Mondrian - inspired patterns , and head to Las Vegas ,
Nevada for their first live gig at Caesars Palace . Subsequent episodes usually feature the band performing in various venues or in their garage . The shows
often contrast suburban life with the adventures of a show - business family on the road .
</item 11>

<item 12>
The Partridge Family
Actor David Cassidy sang lead on most of the records , and actor Shirley Jones can be heard on a few . But the other voices and all the instruments were
recorded by session musicians . The Partridge Family 's instrumental sound was provided by musicians informally known as The Wrecking Crew , who did many of the
pop hits of the day attributed to other performers . The actors pretended to play their instruments . None of the actors sang background ; they lip - synched to
recorded singing by The Love Generation , AKA The Ron Hicklin Singers , composed of brothers John and Tom Bahler , Jackie Ward ( who as Robin Ward had a # 14
hit `` Wonderful Summer '' on Dot Records in 1963 ) , and Ron Hicklin . Actor David Cassidy was originally to lip sync with the rest of the cast , but convinced
Farrell that he could sing and was allowed to join the studio ensemble as the lead singer . He and his step - mother , Shirley , are the only two show actors
allowed to sing for recording . The Partridge Family theme song , produced by Rogers , was shown over opening credits . More than one song was used as the theme
song .
</item 12>

<item 13>
Produced for ABC by Screen Gems, *The Partridge Family* later appeared on Antenna TV when the channel launched in January 2011, through a distribution deal with
Sony Pictures Television, Screen Gems’ successor. The show received Grammy and Golden Globe nominations in 1971–72 and multiple TV Land Award nominations from
2003–07; David Cassidy won for “Hippest Fashion Plate—Male,” and Susan Dey won “Favorite Teen Dream—Female.”
</item 13>

<item 14>
The Partridge Family entry lists its cast—David Cassidy, Shirley Jones, Danny Bonaduce, Susan Dey, Jeremy Gelbwaks, Brian Forster, Suzanne Crough, and Dave
Madden—along with studio and compilation albums, notable singles such as “I Think I Love You,” related articles and spin-offs, and its MusicBrainz identifier.
</item 14>

<item 15>
*The Partridge Family* was an ABC musical sitcom starring Shirley Jones as a widowed mother and David Cassidy as her eldest child. Together with her five
children, she launched a music career. The single-camera series, produced by Screen Gems Television, ran for 25 minutes per episode from September 25, 1970, to
March 23, 1974, with monaural audio. Related shows included *Getting Together*, *Goober and the Ghost Chasers*, and *
</item 15>

<item 16>
Created by Bernard Slade and produced by Bob Claver, *The Partridge Family* was loosely inspired by the Cowsills, though their children were rejected as
untrained and too old. Shirley Jones was cast as mother Shirley Partridge; the unaired 1969 pilot differed substantially from the 1970 version. The show
initially contrasted suburban life with touring, then focused more on the family’s hometown. Fame strained the cast, especially David Cassidy, who challenged
his clean-cut image in
</item 16>

<item 17>
The Partridge Family
Irving Lippman Camera setup Single - camera Running time 25 minutes Production company ( s ) Screen Gems Television ( 1970 -- 1974 ) Distributor Columbia
Pictures Television ( 1974 -- 84 ; 1989 -- 96 ) DFS Program Exchange ( 1984 -- 87 ) The Program Exchange ( 1987 -- 89 ) Columbia TriStar Television ( 1996 --
2002 ) Sony Pictures Television ( 2002 -- present ) Release Original network ABC Audio format Monaural Original release September 25 , 1970 ( 1970 - 09 - 25 )
-- March 23 , 1974 ( 1974 - 03 - 23 ) Chronology Related shows Getting Together Goober and the Ghost Chasers Partridge Family 2200 A.D. The Partridge Family is
an American musical sitcom starring Shirley Jones and featuring David Cassidy . Jones played a widowed mother , and Cassidy played the oldest of her five
children who embarked on a music career .
</item 17>

<item 18>
The Partridge Family
1 hit ( after The Chipmunks and The Archies ) . The song 's companion LP , The Partridge Family Album , reached Number 4 in the Billboard 200 . It was also
awarded a gold disc by the RIAA in December 1970 , having sold over 500,000 copies . A string of hit Partridge singles followed : `` Does n't Somebody Want to
Be Wanted '' , `` I 'll Meet You Halfway '' , `` I Woke Up In Love This Morning '' , `` It 's One of Those Nights ( Yes Love ) '' , `` Am I Losing You '' , ``
Looking Through the Eyes of Love '' , `` Breaking Up Is Hard to Do '' , and `` A Friend and a Lover '' . These singles were showcased on million - selling
albums including Up To Date , Sound Magazine , Shopping Bag , Notebook , Crossword Puzzle , and Bulletin Board . Their holiday album A Partridge Family
Christmas Card was the No. 1 selling Christmas record of 1971 .
</item 18>

<item 19>
The Partridge Family
Tatum claimed that she had submitted a similar premise to Screen Gems prior to 1970 called Baker 's Half - Dozen . The matter was resolved out of court , with
Tatum receiving a reported $150,000 from Screen Gems . The Partridge Family , season 1 Cast and characters ( edit ) Shirley Jones as Shirley Partridge : vocals
, keyboard , tambourine , percussion David Cassidy as Keith Partridge : lead vocals , rhythm guitar , electric lead guitar , banjo Susan Dey as Laurie Partridge
: vocals , harmony , piano , Hammond organ , percussion Danny Bonaduce as Danny Partridge : vocals , bass guitar Jeremy Gelbwaks as Chris Partridge ( season 1 )
: vocals , drums Brian Forster as Chris Partridge ( seasons 2 -- 4 ) : vocals , drums Suzanne Crough as Tracy Partridge : tambourine , percussion Dave Madden as
Reuben Kincaid : band manager Ricky Segall as Ricky Stevens ( season 4 ) : singer Simone , the family 's pet dog ( season 1 only ) On the show 's soundtrack and
records , none of the actors actually played the indicated instruments , and only Jones and primarily Cassidy sang .
</item 19>

<item 20>
*The Partridge Family* was an American musical sitcom that aired on ABC from 1970 to 1974. Set in California, it centered on a fictional family and musical
group. The series was associated with Bell Records, based on singers and musicians, and later adapted into comics.
</item 20>
=== END ITEM id=b2010be0e48cd15b ===

=== ITEM id=3b5f5fcf28c8c252 ===
Gold sentences and facts:
Sentence 0: When following the western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
  Fact 0.0: When following the western side of the African coastline from the equator, the Cape of Good Hope marks the point where a ship begins to travel more eastward than southward.
  Fact 0.1: Portuguese explorer Bartolomeu Dias made the first modern rounding of the Cape of Good Hope in 1488.
  Fact 0.2: The 1488 rounding of the cape by Bartolomeu Dias was a milestone in the attempts by the Portuguese to establish direct trade relations with the Far East.
  Fact 0.3: Herodotus mentioned a claim that the Phoenicians had rounded the cape far earlier.
  Fact 0.4: Bartolomeu Dias called the cape Cabo das Tormentas.
  Fact 0.5: Cabo das Tormentas means 'Cape of Storms' in English.
  Fact 0.6: The Dutch name for Cabo das Tormentas is Stormkaap.
  Fact 0.7: Cabo das Tormentas was the original name of the Cape of Good Hope.

Retrieved items:
<item 1>
The Cape of Good Hope is a rocky Atlantic headland on South Africa’s Cape Peninsula, about 2.3 km west of Cape Point. It is not Africa’s southernmost point—that
is Cape Agulhas—and the Atlantic–Indian ocean-current boundary shifts between the two areas. Bartolomeu Dias reached it in 1488, naming it the Cape of Storms;
Portugal later renamed it to reflect hopes for a sea route to India. A major maritime landmark, it lies within Table
</item 1>

<item 2>
South Pole
Fyodorov Krenkel NP - 36 NP - 37 Sedov Badygin Wiese USS Nautilus USS Skate Plaisted Herbert NS Arktika Barneo Arktika 2007 Mir submersibles Sagalevich
Chilingarov Iceland Greenland Pytheas Brendan Papar Vikings Naddodd Svavarsson Arnarson Norse colonization of the Americas Ulfsson Galti Erik the Red Christian
IV 's expeditions J. Hall Cunningham Lindenov C. Richardson Danish colonization Egede Scoresby Jason Nansen Sverdrup Peary Rasmussen Northwest Passage Northern
Canada Cabot G. Corte - Real M. Corte - Real Frobisher Gilbert Davis Hudson Discovery Bylot Baffin Munk I. Fyodorov Gvozdev HMS Resolution J. Cook HMS Discovery
Clerke Mackenzie Kotzebue J. Ross HMS Griper Parry HMS Hecla Lyon HMS Fury Hoppner Crozier J.C.
</item 2>

<item 3>
After the Berlin Conference, European forces in Somalia prompted Dervish leader Mohammed Abdullah Hassan to unite Somali fighters in the long Somaliland
Campaign. Bantu-speaking ironworkers and herders spread south, absorbing or displacing Khoisan communities; Xhosa reached the Fish River. The medieval
Monomotapa kingdom (c. 1250–1629), centered at Great Zimbabwe, lay between the Zambezi and Limpopo. Dias reached Africa’s southern tip in 1487
</item 3>

<item 4>
Cape of Good Hope
Jump up ^ The first circumnavigation of Africa . livius.org Jump up ^ Sarah Mytton Maury ( 1848 ) . Englishwoman In America . p. 33 . Jump up ^ Along the
Clipper Way , Francis Chichester ; page 78 . Hodder & Stoughton , 1966 . ISBN 0 - 340 - 00191 - 7 Jump up ^ Map of the Park , showing the Cape of Good Hope
section ( retrieved 27 March 2010 ) . Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. 189 -- 190 . ISBN 0 - 8196 -
0138 - 1 . ; online at Google Books Jump up ^ Tozer , Henry F. ( 1997 ) . History of Ancient Geography . Biblo & Tannen . pp. xxiii . ISBN 0 - 8196 - 0138 - 1 .
; online at Google Books Jump up ^ Marco Polo , p.
</item 4>

<item 5>
Cape of Good Hope
Somewhere along the coast of East Africa , he found the remains of the ship . Due to its appearance and the story told by the natives , Eudoxus concluded that
the ship was from Gades and had sailed anti-clockwise around Africa , passing the Cape and entering the Indian Ocean . This inspired him to repeat the voyage
and attempt a circumnavigation of the continent . Organising the expedition on his own account he set sail from Gades and began to work down the African coast .
The difficulties were too great , however , and he was obliged to return to Europe . After this failure he again set out to circumnavigate Africa . His eventual
fate is unknown . Although some , such as Pliny , claimed that Eudoxus did achieve his goal , the most probable conclusion is that he perished on the journey .
In the 1450 Fra Mauro map , the Indian Ocean is depicted as connected to the Atlantic .
</item 5>

<item 6>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 6>

<item 7>
Cape of Good Hope
Contents ( hide ) 1 History 2 Geography 3 Fauna 3.1 Chacma baboons 4 Flora 5 Legends 6 See also 7 References 8 External links History ( edit ) Eudoxus of
Cyzicus ( / ˈjuːdəksəs / ; Greek : Εὔδοξος , Eúdoxos ; fl . c. 130 BC ) was a Greek navigator for Ptolemy VIII , king of the Hellenistic Ptolemaic dynasty in
Egypt , who found the wreck of a ship in the Indian Ocean that appeared to have come from Gades ( today 's Cádiz in Spain ) , rounding the Cape . When Eudoxus
was returning from his second voyage to India the wind forced him south of the Gulf of Aden and down the coast of Africa for some distance . Somewhere along the
coast of East Africa , he found the remains of the ship .
</item 7>

<item 8>
Cape of Good Hope
Fra Mauro puts the following inscription by the southern tip of Africa , which he names the `` Cape of Diab '' , describing the exploration by a ship from the
East around 1420 : Detail of the Fra Mauro Map describing the construction of the junks that navigate in the Indian Ocean . `` Around 1420 a ship , or junk ,
from India crossed the Sea of India towards the Island of Men and the Island of Women , off Cape Diab , between the Green Islands and the shadows . It sailed
for 40 days in a south - westerly direction without ever finding anything other than wind and water . According to these people themselves , the ship went some
2,000 miles ahead until - once favourable conditions came to an end - it turned round and sailed back to Cape Diab in 70 days '' . `` The ships called junks (
lit . `` Zonchi '' ) that navigate these seas carry four masts or more , some of which can be raised or lowered , and have 40 to 60 cabins for the merchants and
only one tiller .
</item 8>

<item 9>
Sub-Saharan Africa
Monomotapa was a medieval kingdom ( c. 1250 -- 1629 ) , which existed between the Zambezi and Limpopo rivers of Southern Africa in the territory of modern - day
Zimbabwe and Mozambique . Its old capital was located at Great Zimbabwe . In 1487 , Bartolomeu Dias became the first European to reach the southernmost tip of
Africa . In 1652 , a victualling station was established at the Cape of Good Hope by Jan van Riebeeck on behalf of the Dutch East India Company . For most of
the 17th and 18th centuries , the slowly expanding settlement was a Dutch possession . Great Britain seized the Cape of Good Hope area in 1795 , ostensibly to
prevent it from falling into the hands of the French but also to use Cape Town in particular as a stop on the route to Australia and India . It was later
returned to the Dutch in 1803 , but soon afterwards the Dutch East India Company declared bankruptcy , and the British annexed the Cape Colony in 1806 . The
Zulu Kingdom was a Southern African tribal state in what is now KwaZulu - Natal in southeastern South Africa .
</item 9>

<item 10>
Cape of Good Hope
Legends ( edit ) The Cape of Good Hope is the legendary home of The Flying Dutchman . Crewed by tormented and damned ghostly sailors , it is doomed forever to
beat its way through the adjacent waters without ever succeeding in rounding the headland . Adamastor is a Greek - type mythological character invented by the
Portuguese poet Luís de Camões in his epic poem Os Lusíadas ( first printed in 1572 ) , as a symbol of the forces of nature Portuguese navigators had to
overcome during their discoveries and more specifically of the dangers Portuguese sailors faced when trying to round the Cape of Storms . See also ( edit ) Cape
Peninsula Cape Horn , its South American counterpart Cape Point Western Cape History of Cape Colony Simon 's Town Postage stamps and postal history of the Cape
of Good Hope References ( edit ) Jump up ^ Every word in isolation ( ˌkaːp də ˌɣudə ˈɦoːp ) . Jump up ^ `` Cape of Good Hope , South Africa - 360 ° Aerial
Panoramas '' . Jump up ^ The first circumnavigation of Africa .
</item 10>

<item 11>
Cape of Good Hope
Contemporary scientific knowledge instead states the southernmost point of Africa is Cape Agulhas about 150 kilometres ( 90 mi ) to the east - southeast . The
currents of the two oceans meet at the point where the warm - water Agulhas current meets the cold water Benguela current and turns back on itself . That
oceanic meeting point fluctuates between Cape Agulhas and Cape Point ( about 1.2 kilometres ( 0.75 mi ) east of the Cape of Good Hope ) . When following the
western side of the African coastline from the equator , however , the Cape of Good Hope marks the point where a ship begins to travel more eastward than
southward . Thus , the first modern rounding of the cape in 1488 by Portuguese explorer Bartolomeu Dias was a milestone in the attempts by the Portuguese to
establish direct trade relations with the Far East ( although Herodotus mentioned a claim that the Phoenicians had done so far earlier ) . Dias called the cape
Cabo das Tormentas ( `` Cape of Storms '' ; Dutch : Stormkaap ) , which was the original name of the `` Cape of Good Hope '' .
</item 11>

<item 12>
Mayflower
This ship was partly owned by John Vassall and was outfitted for Queen Elizabeth in 1588 , during the time of the Spanish Armada , a war for which Vassall
outfitted several ships . However , there are no records of Vassall 's Mayflower after 1594 . The identity of Captain Jones 's Mayflower is based on records of
the time of her home port , her tonnage ( est. 180 -- 200 tons ) , and the master 's name in 1620 in order to avoid confusion with the many other Mayflower
ships . Records dating from August 1609 first note Christopher Jones as master and part owner of the Mayflower when his ship was chartered for a voyage from
London to Trondheim in Norway and back to London . The ship lost an anchor on her return , due to bad weather , and made short delivery of her cargo of herrings
. Litigation resulted , and this was still proceeding in 1612 . Christopher Jones is described in a document of January 1611 as being `` of Harwich '' , and his
ship is called the Mayflower of Harwich ( in the county of Essex ) .
</item 12>

<item 13>
South Pole
Evans Crean Lashly Filchner Australasian Antarctic Expedition SY Aurora Mawson Far Eastern Party Imperial Trans - Antarctic Expedition Endurance Ernest
Shackleton Wild James Caird Ross Sea party Mackintosh Shackleton -- Rowett Expedition Quest IPY IGY Modern research Christensen Byrd BANZARE BGLE Rymill New
Swabia Ritscher Operation Tabarin Marr Operation Highjump Captain Arturo Prat Base British Antarctic Survey Operation Windmill Ketchum Ronne Expedition F. Ronne
E. Ronne Schlossbach Operation Deep Freeze McMurdo Station Commonwealth Trans - Antarctic Expedition Hillary V. Fuchs Soviet Antarctic Expeditions 1st Somov
Klenova Mirny 2nd Tryoshnikov 3rd Tolstikov Antarctic Treaty System Transglobe Expedition Fiennes Burton Lake Vostok Kapitsa Farthest South South Pole HMS
Resolution J. Cook HMS Adventure Furneaux Weddell HMS Erebus J.C.
</item 13>

<item 14>
Cape of Good Hope
They can navigate without a compass , because they have an astrologer , who stands on the side and , with an astrolabe in hand , gives orders to the navigator
`` . ( Text from the Fra Mauro map , 09 - P25 . ) Fra Mauro explained that he obtained the information from `` a trustworthy source '' , who traveled with the
expedition , possibly the Venetian explorer Niccolò da Conti who happened to be in Calicut , India at the time the expedition left : `` What is more , I have
spoken with a person worthy of trust , who says that he sailed in an Indian ship caught in the fury of a tempest for 40 days out in the Sea of India , beyond
the Cape of Soffala and the Green Islands towards west - southwest ; and according to the astrologers who act as their guides , they had advanced almost 2,000
miles . Thus one can believe and confirm what is said by both these and those , and that they had therefore sailed 4,000 miles '' .
</item 14>

<item 15>
Cape of Good Hope
In the Early Modern Era , the first European to reach the cape was the Portuguese explorer Bartolomeu Dias on 12 March 1488 , who named it the `` Cape of Storms
'' ( Cabo das Tormentas ) . It was later renamed by John II of Portugal as `` Cape of Good Hope '' ( Cabo da Boa Esperança ) because of the great optimism
engendered by the opening of a sea route to India and the East . The land around the cape was home to the Khoikhoi people when the Dutch first settled there in
1652 . The Khoikhoi had arrived in these parts about fifteen hundred years before . They were called Hottentots by the Dutch , a term that has now come to be
regarded as pejorative . Dutch colonial administrator Jan van Riebeeck established a resupply camp for the Dutch East India Company some 50 km north of the cape
in Table Bay on 6 April 1652 and this eventually developed into Cape Town . Supplies of fresh food were vital on the long journey around Africa and Cape Town
became known as `` The Tavern of the Seas '' .
</item 15>

<item 16>
Cape of Good Hope
Fra Mauro also comments that the account of the expedition , together with the relation by Strabo of the travels of Eudoxus of Cyzicus from Arabia to Gibraltar
through the southern Ocean in Antiquity , led him to believe that the Indian Ocean was not a closed sea and that Africa could be circumnavigated by her southern
end ( Text from Fra Mauro map , 11 , G2 ) . This knowledge , together with the map depiction of the African continent , probably encouraged the Portuguese to
intensify their effort to round the tip of Africa . Map showing the Cape Peninsula , illustrating the position of the Cape of Good Hope . The main mountains and
their peaks , including Table Mountain , and its relation to the City of Cape Town are shown . Map of the Cape of Good Hope and Cape Agulhas the southernmost
point of Africa . Main article : Cape Colony Reproduction of the Cross of Vasco da Gama at the Cape of Good Hope .
</item 16>

<item 17>
Cape of Good Hope
It remained a British colony until being incorporated into the independent Union of South Africa in 1910 ( now known as the Republic of South Africa ) . The
Portuguese government erected two navigational beacons , Dias Cross and Gama Cross , to commemorate Vasco da Gama and Bartolomeu Dias as explorers who as
mentioned were the first explorers to reach the cape . When lined up , the crosses point to Whittle Rock ( 34 ° 21 ′ 24.63 '' S 18 ° 28 ′ 26.36 '' E ﻿ / ﻿
34.3568417 ° S 18.4739889 ° E ﻿ / - 34.3568417 ; 18.4739889 ) , a large , permanently submerged shipping hazard in False Bay . Two other beacons in Simon 's
Town provide the intersection . Geography ( edit ) Sign at the Cape of Good Hope The Cape of Good Hope is at the southern tip of the Cape Peninsula , about 2.3
kilometres ( 1.4 mi ) west and a little south of Cape Point on the south - east corner .
</item 17>

<item 18>
Mayflower seamen included John Allerton, who signed the Compact, helped explore in the shallop with Thomas English on December 6, 1620, and died before the ship
returned to England in April 1621. English, the shallop’s master, also signed and died before that return; Leiden records call him Thomas England. Ely served
one year and returned to England in December 1621; his first name may have been John or Christopher. William Trevor served
</item 18>

<item 19>
Mayflower
His piloting career began in England about 1609 . In early 1611 , he was pilot of a 300 - ton ship on his first New World voyage , with a three - ship convoy
sailing from London to the new settlement of Jamestown in Virginia . Two other ships were in that convoy , and the three ships brought 300 new settlers to
Jamestown , going first to the Caribbean islands of Dominica and Nevis . While in Jamestown , Clark piloted ships in the area carrying various stores . During
that time , he was taken prisoner in a confrontation with the Spanish ; he was taken to Havana and held for two years , then transferred to Spain where he was
in custody for five years . In 1616 , he was finally freed in a prisoner exchange with England . In 1618 , he was back in Jamestown as pilot of the ship Falcon
. Shortly after his return to England , he was hired as pilot for the Mayflower in 1620 . Masters Mate : Robert Coppin , Pilot . Coppin had prior New World
experience ; he previously hunted whales in Newfoundland and sailed the coast of New England .
</item 19>

<item 20>
South Pole
Exploration ( edit ) See also : History of Antarctica , List of Antarctic expeditions , Heroic Age of Antarctic Exploration , and Farthest South Pre-1900 ( edit
) In 1820 , several expeditions claimed to have been the first to have sighted Antarctica , with the very first being the Russian expedition led by Faddey
Bellingshausen and Mikhail Lazarev . The first landing was probably just over a year later when American Captain John Davis , a sealer , set foot on the ice .
The basic geography of the Antarctic coastline was not understood until the mid-to - late 19th century . American naval officer Charles Wilkes claimed (
correctly ) that Antarctica was a new continent , basing the claim on his exploration in 1839 -- 40 , while James Clark Ross , in his expedition of 1839 -- 43 ,
hoped that he might be able to sail all the way to the South Pole . ( He was unsuccessful . ) 1900 -- 1950 ( edit ) Amundsen 's party at the South Pole ,
December 1911 .
</item 20>
=== END ITEM id=3b5f5fcf28c8c252 ===

=== ITEM id=a448952ceb2dbe6a ===
Gold sentences and facts:
Sentence 0:  In 2010, he began providing vocals and guitar in the pop rock band Ashland HIGH.
  Fact 0.0: In 2010, the person referred to as "he" began providing vocals in the pop rock band Ashland HIGH.
  Fact 0.1: In 2010, the person referred to as "he" began providing guitar in the pop rock band Ashland HIGH.
Sentence 1: Jizzy Pearl (born James Wilkinson) is an American vocalist that was born on March 17, 1958, in Chicago, Illinois.
  Fact 1.0: Jizzy Pearl was born James Wilkinson.
  Fact 1.1: Jizzy Pearl is an American vocalist.
  Fact 1.2: Jizzy Pearl was born on March 17, 1958.
  Fact 1.3: Jizzy Pearl was born in Chicago, Illinois.

Retrieved items:
<item 1>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 1>

<item 2>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 2>

<item 3>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 3>

<item 4>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 4>

<item 5>
Graph query row:
person: Trace Cyrus
occupation: ['musician', 'backing vocalist', 'bassist', 'vocalist', 'guitarist']
relationship: MEMBER_OF
member_of: Metro Station
</item 5>

<item 6>
Bad Acid Trip
Bad Acid Trip is an American metal band, currently signed to System of a Down lead singer Serj Tankian's record label, Serjical Strike Records.

 Their 2004 album, "Lynch the Weirdo", was produced by Daron Malakian, another System of a Down member.

 In 2006 they performed on the second stage at the Ozzfest summer tour.

 The band has three full-length releases ("For the Weird by the Weird", "Lynch the Weirdo", and "Humanly Possible") and multiple EPs.
</item 6>

<item 7>
Quiet Riot 10
Quiet Riot 10 (also alternatively known as just 10, or Quiet Riot Number 10) is the twelfth studio album by the heavy metal band Quiet Riot, which was released
on June 27, 2014.

 It is their first studio album since 1988's "QR" not to feature longtime and founding vocalist Kevin DuBrow in any newly recorded material, due to his death in
November 2007.

 It is also the band's first album since reuniting in 2010.

 Although a studio album, the final four tracks on "Quiet Riot 10" are live performances taken from some of the band's final shows with DuBrow in 2007.

 Love/Hate vocalist Jizzy Pearl joined the band in November 2013 and performs lead vocals on the six studio tracks.
</item 7>

<item 8>
Brother Clyde (album)
Brother Clyde is the debut studio album from alternative rock group Brother Clyde.

 It is the first side-project from country music singer Billy Ray Cyrus.

 The album features duets with Cyrus' son Trace Cyrus as well as Dolly Parton, who Cyrus said "wanted to rock."

 It was released on August 10, 2010.

 Its first single, "Lately", which features rapper King Phaze, was issued to digital retailers on June 29, 2010, and a music video, which was directed by Cyrus,
was released for the song in July 2010.
</item 8>

<item 9>
Ron Cyrus
Ronald Ray "Ron" Cyrus (July 10, 1935 – February 28, 2006) was an American Democratic politician and public servant in Greenup County, Kentucky.

 He was the father of American country music singer/actor Billy Ray Cyrus and the paternal grandfather of Trace Cyrus, Miley Cyrus and Noah Cyrus.
</item 9>

<item 10>
Jimmy Chamberlin
James Joseph Chamberlin (born June 10, 1964) is an American drummer and record producer.

 He is best known as the drummer for the alternative rock band The Smashing Pumpkins.

 Following the 2000 breakup of the band, Chamberlin joined Pumpkins frontman Billy Corgan in the supergroup Zwan and also formed his own group, the Jimmy
Chamberlin Complex.

 In 2005, Chamberlin joined Corgan in reforming The Smashing Pumpkins; he eventually left the group in March 2009, though he returned again in 2015 for a summer
tour.

 He performed in the group Skysaw until 2012.

 He is currently active under the Jimmy Chamberlin Complex name.

 In addition to his current work as CEO, Chamberlin has joined Chicago jazz saxophonist Frank Catalano for a string of 2013–15 performances in the Chicago area.

 An EP by Catalano and Chamberlin "Love Supreme Collective - EP" was released on the 29th of July 2014.
</item 10>

<item 11>
Jizzy Pearl
Jizzy Pearl (born James Wilkinson) is an American vocalist that was born on March 17, 1958, in Chicago, Illinois.

 He's had notable performances in several heavy metal and hard rock groups.

 He first fronted the band Data Clan, which eventually became Love/Hate.

 Pearl has also sung for L.A. Guns, Ratt, Adler's Appetite, and other, lesser known acts.
</item 11>

<item 12>
Shrinking Violet (album)
Shrinking Violet is the sixth album by glam metal band L.A. Guns, first released on June 1, 1999, through Perris Records, and is the only L.A. Guns album with
singer Jizzy Pearl.

 The album was reissued, with bonus tracks and new artwork, on May 24, 2010, through Favored Nations.

 The album was produced by former Guns N' Roses guitarist Gilby Clarke who also provided additional guitars on the track "Dreamtime".
</item 12>

<item 13>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 13>

<item 14>
Noah Cyrus
Noah Lindsey Cyrus (born January 8, 2000) is an American actress and singer.

 She voiced the title role in the English version of the 2009 animated feature film "Ponyo".

 In 2016, she released her debut single "Make Me (Cry)", featuring vocals from Labrinth.

 Her debut album is set to be released in late 2017.

 She is the youngest daughter of Tish Cyrus and Billy Ray Cyrus and the younger sister of Miley Cyrus and Trace Cyrus.
</item 14>

<item 15>
Trace Cyrus
Trace Dempsey Cyrus (born Neil Timothy Helson; February 24, 1989) is an American musician.

 The son of country singer Billy Ray Cyrus and brother of recording artist Miley Cyrus, he is the backing vocalist and bassist of the band Metro Station.

 He left the band in 2010 but returned in 2014.

 In 2010, he began providing vocals and guitar in the pop rock band Ashland HIGH.

 He also owns the clothing company From Backseats to Bedrooms.
</item 15>

<item 16>
Graph query row:
person: Jizzy Pearl
occupation: vocalist
relationship: MEMBER_OF
member_of: L.A. Guns
</item 16>

<item 17>
Chad Gilbert
Chad Everett Gilbert (born March 9, 1981) is an American musician and record producer.

 He is a founding member of the rock band New Found Glory, for whom he plays lead guitar, composes music and provides backing vocals.

 He was also the lead vocalist for New Found Glory's now-defunct side-project, International Superheroes of Hardcore.

 Additionally, Gilbert was the vocalist for the hardcore punk band Shai Hulud between 1995 and 1998, and he rejoined the band in 2012.
</item 17>

<item 18>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 18>

<item 19>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 19>

<item 20>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 20>
=== END ITEM id=a448952ceb2dbe6a ===

=== ITEM id=8a5b9b4b24ae286a ===
Gold sentences and facts:
Sentence 0: Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005
  Fact 0.0: Trista Sutter is known for being a reality television star.
  Fact 0.1: Trista Sutter's professional partner is Louis Van Amstel.
  Fact 0.2: Trista Sutter was eliminated 1st on June 8, 2005.
  Fact 0.3: Evander Holyfield is a professional boxer.
  Fact 0.4: Evander Holyfield's professional partner is Edyta Sliwinska.
  Fact 0.5: Evander Holyfield was eliminated 2nd on June 15, 2005.
  Fact 0.6: Rachel Hunter is a supermodel and actress.
  Fact 0.7: Rachel Hunter's professional partner is Jonathan Roberts.
  Fact 0.8: Rachel Hunter was eliminated 3rd on June 22, 2005.
  Fact 0.9: Joey McIntyre is a New Kids on the Block singer.
  Fact 0.10: Joey McIntyre's professional partner is Ashly DelGrosso.
  Fact 0.11: Joey McIntyre finished in third place on June 29, 2005.
  Fact 0.12: John O'Hurley is an actor and game show host.
  Fact 0.13: John O'Hurley's professional partner is Charlotte Jorgensen.
  Fact 0.14: John O'Hurley finished as runner-up on July 6, 2005.
  Fact 0.15: Kelly Monaco is an actress.
  Fact 0.16: Kelly Monaco's professional partner is Alec Mazo.
  Fact 0.17: Kelly Monaco was the winner on July 6, 2005.

Retrieved items:
<item 1>
Dancing with the Stars (U.S. season 1)
8 , 9 ) Freestyle `` I Am What I Am '' -- Gloria Gaynor Dance chart ( edit ) Highest scoring dance Lowest scoring dance Couple 5 6 Kelly and Alec Waltz Rumba
Jive Samba Viennese Waltz Foxtrot Paso doble Samba Freestyle John and Charlotte Cha - cha - cha Quickstep Tango Samba Viennese Waltz Foxtrot Paso doble
Quickstep Freestyle Joey and Ashly Cha - cha - cha Quickstep Jive Samba Viennese Waltz Foxtrot Paso doble Rachel and Jonathan Waltz Rumba Tango Samba Viennese
Waltz Evander and Edyta Cha - cha - cha Quickstep Jive Trista and Louis Waltz Rumba References ( edit ) Jump up ^ Associated Press ( 2005 - 06 - 08 ) . `` '
Dancing With the Stars ' Debuts in 2nd Place '' . FoxNews . Retrieved 2009 - 05 - 06 . Jump up ^ Maynard , John ( 2005 - 07 - 13 ) .
</item 1>

<item 2>
Dancing with the Stars (U.S. season 1)
Dancing with the Stars ( U.S. season 1 ) - wikipedia Dancing with the Stars ( U.S. season 1 ) Jump to : navigation , search Dancing with the Stars ( season 1 )
Country of origin United States No. of episodes 8 Release Original network ABC Original release June 1 -- July 6 , 2005 Additional information Celebrity winner
Kelly Monaco Professional winner Alec Mazo Season chronology Next → Season 2 The first season of Dancing with the Stars ( U.S. ) debuted on ABC on June 1 , 2005
. Six celebrities were paired with six professional ballroom dancers . Tom Bergeron and Lisa Canning were the hosts for this season . The judges were Carrie Ann
Inaba , Len Goodman , and Bruno Tonioli . The premiere drew over 13 million viewers , the second biggest summer debut ever for an American reality series after
Survivor . The second week climbed to 15 million viewers , and the show climbed to No. 1 in the summer 2005 TV season ratings , where it remained for the
remainder of the season . The season finale aired July 6 , 2005 .
</item 2>

<item 3>
Dancing on Ice
The contestants for the first series were : Celebrity Known for Professional partner Status Tamara Beckwith Socialite Sergey Malyshev Eliminated 1st Andi Peters
TV presenter Tamara Sharp Eliminated 2nd Andrea McLean TV presenter Doug Webster Eliminated 3rd John Barrowman Actor & singer Olga Sharutenko Eliminated 4th
Sean Wilson Actor Marika Humphreys Eliminated 5th Kelly Holmes Olympic middle distance runner Todd Sand Eliminated 6th David Seaman Retired footballer Pam
O'Connor Eliminated 7th Bonnie Langford Actress Matt Evers Third place Stefan Booth Actor & singer Kristina Lenko Runner - up Gaynor Faye Actress Daniel Whiston
Winner Series 2 ( 2007 ) Main article : Dancing on Ice ( series 2 ) The second series began on Saturday 20 January 2007 . In it , 11 celebrities competed ,
compared to ten in the first series . The final was held on Saturday 17 March 2007 . Phillip Schofield and Holly Willoughby returned to co-present , while Nicky
Slater , Jason Gardiner , Karen Barber and Robin Cousins returned to The Ice Panel .
</item 3>

<item 4>
Dancing with the Stars (U.S. season 1)
Rank by average Place Couple Total Number of dances Average John & Charlotte 199 8 24.9 Rachel & Jonathan 95 23.8 Kelly & Alec 179 8 22.4 Joey & Ashly 128 6
21.3 5 6 Trista & Louis 37 18.5 6 5 Evander & Edyta 45 15.0 Pro 's average chart ( edit ) Rank by average Place Couple Average Charlotte Jorgensen 24.9 6 Louis
van Amstel 21.8 Alec Mazo 20.6 Jonathan Roberts 19.4 5 5 Edyta Sliwinska 19.1 6 Ashly DelGrosso 16.
</item 4>

<item 5>
Dancing with the Stars (U.S. season 1)
8 , 7 ) Tango `` Dance with Me '' -- Debelah Morgan Safe Joey & Ashly 22 ( 7 , 7 , 8 ) Jive `` I 'm Still Standing '' -- Elton John Bottom two Week 4 ( edit )
Running order Couple Score Dance Music Result Joey & Ashly 20 ( 7 , 6 , 7 ) Samba `` Tequila '' -- The Champs Safe Rachel & Jonathan 25 ( 7 , 9 , 9 ) Samba ``
Soul Bossa Nova '' -- Quincy Jones Eliminated John & Charlotte 21 ( 7 , 8 , 6 ) Samba `` Just The Two of Us '' -- Grover Washington , Jr. and Bill Withers
Bottom two Kelly & Alec 26 ( 9 , 9 , 8 ) Samba `` Bailamos '' -- Enrique Iglesias Safe John & Charlotte Rachel & Jonathan Kelly & Alec Joey & Ashly N / A
Viennese Waltz `` I Got You Babe '' -- Sonny & Cher Week 5 ( edit ) Running order Couple Score Dance Music Result John & Charlotte 27 ( 9 , 9 ,
</item 5>

<item 6>
Dancing with the Stars (U.S. season 1)
Jump up ^ Maynard , John ( 2005 - 07 - 13 ) . `` ABC Cuts In : ' Dancing ' Racks Up No. 1 Summer Ratings '' . The Washington Post . Retrieved 2009 - 05 - 06 .
Jump up ^ https://web.archive.org/web/20050521021850/http://abc.go.com/primetime/dancing/bios/cast.html Jump up ^ `` Dancing with the Stars : Episode 101 '' .
TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 102 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the
Stars : Episode 103 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 104 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up
^ `` Dancing with the Stars : Episode 105 '' . TV.com .
</item 6>

<item 7>
Dancing with the Stars (U.S. season 1)
The season finale aired July 6 , 2005 . Contents ( hide ) 1 Couples 2 Scoring chart 2.1 Average chart 2.2 Pro 's average chart 3 Highest and lowest scoring
performances 4 Couples ' highest and lowest scoring performances 5 Weekly scores and songs 5.1 Week 1 5.2 Week 2 5.3 Week 3 5.4 Week 4 5.5 Week 5 5.6 Week 6 :
Finale 5.7 Dance off 6 Dance chart 7 References 8 External links Couples ( edit ) This section does not cite any sources . Please help improve this section by
adding citations to reliable sources . Unsourced material may be challenged and removed .
</item 7>

<item 8>
The first U.S. season of *Dancing with the Stars* aired on ABC June 1–July 6, 2005, with six celebrity–professional pairs across eight episodes. Hosted by Tom
Bergeron and Lisa Canning, it featured judges Carrie Ann Inaba, Len Goodman, and Bruno Tonioli. Kelly Monaco and Alec Mazo won; John O’Hurley and Charlotte
Jorgensen were runners-up, and Joey McIntyre and Ashly DelGrosso placed third
</item 8>

<item 9>
Dancing with the Stars (U.S. season 1)
9 , 9 ) Foxtrot `` Let There Be Love '' -- Nat King Cole Safe 27 ( 9 , 9 , 9 ) Paso doble `` España cañí '' -- Mexicana Aleque la - Band Kelly & Alec 22 ( 8 , 7
, 7 ) Foxtrot `` Do n't Know Why '' -- Norah Jones Bottom two 25 ( 9 , 8 , 8 ) Paso doble `` Bamboleo '' -- Gipsy Kings Joey & Ashly 20 ( 8 , 6 , 6 ) Foxtrot ``
Big Spender '' -- Shirley Bassey from Sweet Charity Third place 25 ( 9 , 8 , 8 ) Paso doble `` Eye of the Tiger '' -- Survivor Week 6 : Finale ( edit ) Running
order Couple Score Dance Music Result John & Charlotte 27 ( 9 , 9 , 9 ) Quickstep `` Let 's Face The Music and Dance '' -- Irving Berlin Runner - up 27 ( 9 , 9
,
</item 9>

<item 10>
Dancing with the Stars (U.S. season 1)
Martinez Donald Driver Melissa Rycroft Kellie Pickler Amber Riley Meryl Davis Alfonso Ribeiro Rumer Willis Bindi Irwin Nyle DiMarco Laurie Hernandez Rashad
Jennings Jordan Fisher Professional Alec Mazo Cheryl Burke Julianne Hough Mark Ballas Derek Hough Kym Johnson Karina Smirnoff Peta Murgatroyd Tony Dovolani
Maksim Chmerkovskiy Witney Carson Valentin Chmerkovskiy Emma Slater Lindsay Arnold Spin - off Dancing with the Stars Junior Games Dancing with the Stars We
Dance ! Retrieved from `` https://en.wikipedia.org/w/index.php?title=Dancing_with_the_Stars_(U.S._season_1)&oldid=809378398 '' Categories : Dancing with the
Stars ( U.S. TV series ) 2005 American television seasons Hidden categories : Television season articles that use custom fields Infobox television season
articles that use the season name parameter Articles needing additional references from August 2015 All articles needing additional references Talk Contents
About Wikipedia Español Français Edit links This page was last edited on 8 November 2017 , at 18 : 55 .
</item 10>

<item 11>
Dancing with the Stars (U.S. season 1)
They finished third . Scoring chart ( edit ) Couple Place 1 + 2 5 6 Kelly & Alec 13 17 30 21 26 22 + 25 = 47 25 + 30 = 55 John & Charlotte 20 26 46 24 21 27 +
27 = 54 27 + 27 = 54 Joey & Ashly 20 21 41 22 20 20 + 25 = 45 Rachel & Jonathan 20 24 44 26 25 Evander & Edyta 5 18 14 32 13 Trista & Louis 6 18 19 37 indicates
the eliminated couple that week indicates the returning couple that was last to be called safe indicates the winning couple indicates the runner - up couple
indicates the third place couple Red numbers indicate the couples with the lowest score for each week Green numbers indicate the couples with the highest score
for each week Average chart ( edit ) This table only counts for dances scored on a traditional 30 - point scale . Rank by average Place Couple Total Number of
dances Average John & Charlotte 199 8 24.
</item 11>

<item 12>
Dancing with the Stars (U.S. season 1)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 12>

<item 13>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 13>

<item 14>
Dancing with the Stars (U.S. season 1)
7 , 6 ) Rumba `` Endless Love '' -- Diana Ross and Lionel Richie Eliminated John & Charlotte 26 ( 8 , 9 , 9 ) Quickstep `` Let 's Face The Music and Dance '' --
Irving Berlin Safe Kelly & Alec 17 ( 5 , 6 , 6 ) Rumba `` Hero '' -- Enrique Iglesias Safe Evander & Edyta 14 ( 5 , 4 , 5 ) Quickstep `` It Do n't Mean a Thing
'' -- Duke Ellington Safe Week 3 ( edit ) Running order Couple Score Dance Music Result Evander & Edyta 13 ( 5 , 4 , 4 ) Jive `` Reet Petite '' -- Jackie Wilson
Eliminated Rachel & Jonathan 26 ( 8 , 9 , 9 ) Tango `` Toxic '' -- Britney Spears Safe Kelly & Alec 21 ( 6 , 7 , 8 ) Jive `` Footloose '' -- Kenny Loggins Safe
John & Charlotte 24 ( 9 , 8 ,
</item 14>

<item 15>
Dancing with the Stars (U.S. season 1)
9 , 9 ) Freestyle `` I 'm So Excited '' -- The Pointer Sisters Kelly & Alec 25 ( 7 , 9 , 9 ) Samba `` Bailamos '' -- Enrique Iglesias Winner 30 ( 10 , 10 , 10 )
Freestyle `` Let 's Get Loud '' -- Jennifer Lopez Dance off ( edit ) Running order Couple Score Style Music Result Kelly & Alec 25 ( 7 , 9 , 9 ) Cha - cha - cha
`` Lady Marmalade '' -- All Saints Runner - up 24 ( 9 , 7 , 8 ) Quickstep `` Diamonds are a Girl 's Best Friend '' -- Marilyn Monroe 25 ( 8 , 8 , 9 ) Freestyle
`` Get The Party Started '' -- Pink John & Charlotte 22 ( 7 , 8 , 7 ) Rumba `` The Look of Love '' -- Anita Baker Winner 30 ( 10 , 10 , 10 ) Waltz `` You Light
Up My Life '' -- Whitney Houston 25 ( 8 , 8 ,
</item 15>

<item 16>
Dancing with the Stars (U.S. season 1)
Jump up ^ `` Dancing with the Stars : Episode 105 '' . TV.com . Retrieved 2009 - 05 - 06 . Jump up ^ `` Dancing with the Stars : Episode 106 '' . TV.com .
Retrieved 2009 - 05 - 06 . External links ( edit ) Official website ( hide ) Dancing with the Stars ( U.S. TV series ) Seasons 5 6 7 8 9 10 11 12 13 14 15 16 17
18 19 20 21 22 23 24 25 Participants List of competitors Winners Celebrity Kelly Monaco Drew Lachey Emmitt Smith Apolo Anton Ohno Hélio Castroneves Kristi
Yamaguchi Brooke Burke Shawn Johnson Donny Osmond Nicole Scherzinger Jennifer Grey Hines Ward J.R.
</item 16>

<item 17>
Dancing with the Stars (U.S. season 1)
Couples Highest Scoring Dances Lowest Scoring Dances Kelly & Alec Freestyle ( 30 ) Waltz ( 13 ) John & Charlotte Foxtrot , Paso doble , Quickstep & Freestyle (
27 ) Cha - cha - cha ( 20 ) Joey & Ashly Paso doble ( 25 ) Cha - cha - cha , Samba and Foxtrot ( 20 ) Rachel & Jonathan Tango ( 26 ) Waltz ( 20 ) Evander &
Edyta Cha - cha - cha ( 18 ) Jive ( 13 ) Trista & Louis Rumba ( 19 ) Waltz ( 18 ) Weekly scores and songs ( edit ) Unless indicated otherwise , individual
judges scores given in the charts below ( given in parentheses ) are listed in this order from left to right : Carrie Ann Inaba , Len Goodman , Bruno Tonioli .
Week 1 ( edit ) Running order Couple Score Dance Music Joey & Ashly 20 ( 7 , 7 , 6 ) Cha - cha - cha `` Crazy in Love '' -- Beyoncé Rachel & Jonathan 20 ( 7 , 6
,
</item 17>

<item 18>
Dancing with the Stars (U.S. season 1)
6 , 7 ) Waltz `` Three Times A Lady '' -- Lionel Richie Evander & Edyta 18 ( 5 , 7 , 6 ) Cha - cha - cha `` Respect '' -- Aretha Franklin Kelly & Alec 13 ( 5 ,
4 , 4 ) Waltz `` I Have Nothing '' -- Whitney Houston John & Charlotte 20 ( 7 , 7 , 6 ) Cha - cha - cha `` September '' -- Earth , Wind & Fire Trista & Louis 18
( 6 , 6 , 6 ) Waltz `` Come Away with Me '' -- Norah Jones Week 2 ( edit ) Running order Couple Score Dance Music Result Rachel & Jonathan 24 ( 8 , 8 , 8 )
Rumba `` I Do n't Wanna Miss a Thing '' -- Aerosmith from Armageddon Bottom two Joey & Ashly 21 ( 8 , 7 , 6 ) Quickstep `` You 're The One That I Want '' --
John Travolta and Olivia Newton - John Safe Trista & Louis 19 ( 6 , 7 ,
</item 18>

<item 19>
Dancing with the Stars (U.S. season 1)
Unsourced material may be challenged and removed . ( August 2015 ) ( Learn how and when to remove this template message ) The six professionals and celebrities
that competed were : Celebrity Notability ( known for ) Professional partner Status Trista Sutter Reality television star Louis Van Amstel Eliminated 1st on
June 8 , 2005 Evander Holyfield Professional boxer Edyta Sliwinska Eliminated 2nd on June 15 , 2005 Rachel Hunter Supermodel & actress Jonathan Roberts
Eliminated 3rd on June 22 , 2005 Joey McIntyre New Kids on the Block singer Ashly DelGrosso Third place on June 29 , 2005 John O'Hurley Actor & game show host
Charlotte Jorgensen Runner - up on July 6 , 2005 Kelly Monaco Actress Alec Mazo Winner on July 6 , 2005 † Kelly Monaco returned for the All - Stars season ,
where this time she was paired with Valentin Chmerkovskiy . They finished third .
</item 19>

<item 20>
Dancing with the Stars (U.S. season 1)
1 6 Ashly DelGrosso 16.7 Highest and lowest scoring performances ( edit ) Dance Celebrity Highest score Celebrity Lowest score Cha - cha - cha John O'Hurley
Joey McIntyre 20 Evander Holyfield 18 Waltz Rachel Hunter 20 Kelly Monaco 13 Rumba Rachel Hunter 24 Kelly Monaco 17 Quickstep John O'Hurley 27 Evander Holyfield
14 Jive Joey McIntyre 22 Evander Holyfield 13 Tango Rachel Hunter 26 John O'Hurley 24 Samba Kelly Monaco 26 Joey McIntyre 20 Paso doble John O'Hurley 27 Kelly
Monaco Joey McIntyre 25 Foxtrot John O'Hurley 27 Joey McIntyre 20 Freestyle Kelly Monaco 30 John O'Hurley 27 Trista Sutter is the only star to not land on this
list Couples ' highest and lowest scoring performances ( edit ) According to the traditional 30 - point scale .
</item 20>
=== END ITEM id=8a5b9b4b24ae286a ===
