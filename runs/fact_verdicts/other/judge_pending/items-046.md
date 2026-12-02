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

=== ITEM id=d09cce72cf08149f ===
Gold sentences and facts:
Sentence 0: The village of New Earswick was built as a genuine mixed community . There was housing for both workers and managers , in a green setting with gardens for each home with its own 2 fruit trees . It was founded by the York philanthropist , Joseph Rowntree , who was quoted as saying , `` I do not want to establish communities bearing the stamp of charity but rather of rightly ordered and self governing communities '' . The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
  Fact 0.0: New Earswick was built as a genuine mixed community.
  Fact 0.1: New Earswick had housing for both workers and managers.
  Fact 0.2: New Earswick is set in a green setting.
  Fact 0.3: Each home in New Earswick had a garden.
  Fact 0.4: Each home in New Earswick had its own 2 fruit trees.
  Fact 0.5: New Earswick was founded by the York philanthropist Joseph Rowntree.
  Fact 0.6: Joseph Rowntree said he did not want to establish communities bearing the stamp of charity but rather of rightly ordered and self governing communities.
  Fact 0.7: The first 28 houses of New Earswick were built between 1902 and 1904.
  Fact 0.8: The architect Raymond Unwin built the first 28 houses of New Earswick.
  Fact 0.9: The Joseph Rowntree Village Trust, now the Joseph Rowntree Housing Trust, was established after the first houses were built to continue building and manage the new village.
  Fact 0.10: The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation.
Sentence 1: As a result of the report , Joseph Rowntree 's conviction that it must be possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the north of the centre of York . The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City .
  Fact 1.0: Joseph Rowntree's conviction followed from a report.
  Fact 1.1: Joseph Rowntree was convinced it must be possible to provide better housing for people on low incomes.
  Fact 1.2: Joseph Rowntree acquired 150 acres of land near the village of Earswick.
  Fact 1.3: The land near Earswick is two and a half miles north of the centre of York.
  Fact 1.4: The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new 'garden' village.
  Fact 1.5: Raymond Unwin and Barry Parker were commissioned to produce the detailed designs for the first houses of the new garden village.
  Fact 1.6: Raymond Unwin and Barry Parker designed the garden cities of Letchworth and Welwyn Garden City.

Retrieved items:
<item 1>
New Earswick
Steve Webster , 10 times FIM Sidecar World Championships , world champion was born and raised in the village. . Gallery ( edit ) Views of New Earswick The Folk
Hall in New Earswick White Rose Avenue in New Earswick Westfield Beck behind housing on the west of New Earswick References ( edit ) Jump up ^ `` Civil Parish
population 2011 '' . Neighbourhood Statistics . Office for National Statistics . Retrieved 19 February 2016 . Jump up ^ `` Village History '' . Retrieved 12
December 2010 . Jump up ^ `` Village planning '' . Retrieved 12 December 2010 . Jump up ^ `` New Earswick : a village of new ideas '' . BBC . Retrieved 29 March
2014 . Jump up ^ `` Couoncillors '' . Retrieved 12 December 2010 . ^ Jump up to : `` Village Information '' ( PDF ) . Archived from the original ( PDF ) on 4
October 2013 . Retrieved 12 December 2010 .
</item 1>

<item 2>
Sir Gawain and the Green Knight
`` The Holy Head and the Wirral '' . Travels With Sir Gawain . Ithaca Univ . Retrieved 2007 - 06 - 21 . Jump up ^ Twomey , Michael . `` Hautdesert '' . Travels
With Sir Gawain . Ithaca Univ . Retrieved 2007 - 06 - 21 . Jump up ^ Twomey , Michael . `` The Green Chapel '' . Travels With Sir Gawain . Ithaca Univ .
Retrieved 2007 - 06 - 21 . Jump up ^ RWV Elliott . `` Searching for the Green Chapel '' in JK Lloyd Jones ( ed ) . Chaucer 's Landscapes and Other Essays . Aust
. Scholarly Publishing . Melbourne ( 2010 ) pp 293 -- 303 at p300 . Jump up ^ https://sites.google.com/site/travelswithsirgawain/ Jump up ^ Rudd , Gillian .
</item 2>

<item 3>
Sir Gawain and the Green Knight
Lander 's argument about the superiority of the denizens of Hautdesert hinges on the lack of self - awareness present in Camelot , which leads to an unthinking
populace that frowns on individualism . In this view , it is not Bertilak and his people , but Arthur and his court , who are the monsters . Gawain 's journey (
edit ) Several scholars have attempted to find a real - world correspondence for Gawain 's journey to the Green Chapel . The Anglesey islands , for example ,
are mentioned in the poem . They exist today as a single island off the coast of Wales . In line 700 , Gawain is said to pass the `` Holy Head '' , believed by
many scholars to be either Holywell or the Cistercian abbey of Poulton in Pulford . Holywell is associated with the beheading of Saint Winifred . As the story
goes , Winifred was a virgin who was beheaded by a local leader after she refused his sexual advances . Her uncle , another saint , put her head back in place
and healed the wound , leaving only a white scar .
</item 3>

<item 4>
New Earswick
Economy ( edit ) Unlike the villages of Port Sunlight , Saltaire and Bournville the village was not designed specifically for the workforce of the nearby Joseph
Rowntree Cocoa Works although some do earn their living at the factory which was taken over by Swiss firm , Nestle . Transport ( edit ) Transdev York operate a
bus service that stops in the village as part of the Askham Bar to Clifton Moor route . First Group operate two bus services that stop in the village as part of
the Wigginton to Acomb and Haxby to York City Centre routes . New Earswick was served by Earswick railway station on the York to Beverley Line between 1847 and
1965 . Education ( edit ) There are both primary and secondary schools in New Earswick . New Earswick Primary School was built in 1912 . The primary school is
one of eight Integrated Children 's Centres in York . Joseph Rowntree School is a secondary school and was built in 1941 . In 2006 , the Joseph Rowntree School
secured £ 27million for a complete rebuild that was completed in late 2009 .
</item 4>

<item 5>
Factory
Richard Arkwright is the person credited with inventing the prototype of the modern factory . After he patented his water frame in 1769 , he established
Cromford Mill , in Derbyshire , England , significantly expanding the village of Cromford to accommodate the migrant workers new to the area . The factory
system was a new way of organizing labour made necessary by the development of machines which were too large to house in a worker 's cottage . Working hours
were as long as they had been for the farmer , that is , from dawn to dusk , six days per week . Overall , this practice essentially reduced skilled and
unskilled workers to replaceable commodities . Arkwright 's factory was the first successful cotton spinning factory in the world ; it showed unequivocally the
way ahead for industry and was widely copied . Between 1820 and 1850 mechanized factories supplanted traditional artisan shops as the predominant form of
manufacturing institution , because the larger - scale factories enjoyed a significant technological advantage over the small artisan shops . The earliest
factories ( using the factory system ) developed in the cotton and wool textiles industry . Later generations of factories included mechanized shoe production
and manufacturing of machinery , including machine tools .
</item 5>

<item 6>
New Earswick
The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for
its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City . The building of New Earswick created a balanced village community
where rents were kept low , but still represented a modest commercial return on the capital invested . Houses were open to any working people , not just
Rowntree employees . The village was to be a demonstration of good practice . The Trust Deed of the Joseph Rowntree Village Trust , which was set up in 1904 to
build and manage New Earswick , safeguarded generous open green space . All the grass verges were planted with trees after which almost all the roads are named
. The village was built with bricks that were made in the brickworks on the outskirts of New Earswick . From 1950 the brickyard , which closed down in the 1930s
, was developed into a nature reserve . Due to their religious beliefs , The Rowntree family decreed there would not be a public house in the village .
</item 6>

<item 7>
New Earswick
Retrieved 12 December 2010 . Jump up ^ `` Procol Harum and Pink Floyd play New Earswick '' . Archived from the original on 30 March 2014 . Jump up ^ `` Transdev
Bus Service '' . Retrieved 12 December 2010 . Jump up ^ `` First Bus Services '' . Retrieved 12 December 2010 . Jump up ^ Butt , R.V.J. ( 1995 ) . The Directory
of Railway Stations : details every public and private passenger station , halt , platform and stopping place , past and present ( 1st ed . ) . Sparkford :
Patrick Stephens Ltd . ISBN 978 - 1 - 85260 - 508 - 7 . OCLC 60251199 . Jump up ^ `` Primary School '' . Retrieved 12 December 2010 . Jump up ^ `` Catchment
Area '' ( PDF ) . Retrieved 12 December 2010 . Jump up ^ `` Cricket '' . Retrieved 16 March 2014 . Jump up ^ `` New Earswick All Blacks '' .
</item 7>

<item 8>
New Earswick
New Earswick - wikipedia New Earswick Jump to : navigation , search New Earswick New Earswick New Earswick shown within North Yorkshire Population 2,737 ( 2011
) OS grid reference SE609555 Civil parish New Earswick Unitary authority City of York Ceremonial county North Yorkshire Region Yorkshire and the Humber Country
England Sovereign state United Kingdom Post town YORK Postcode district YO32 Dialling code 01904 Police North Yorkshire Fire North Yorkshire Ambulance Yorkshire
EU Parliament Yorkshire and the Humber UK Parliament York Outer List of places UK England Yorkshire 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N
1.072380 ° W ﻿ / 53.992020 ; - 1.072380 Coordinates : 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N 1.072380 ° W ﻿ / 53.992020 ; - 1.
</item 8>

<item 9>
Winnie-the-Pooh
For example , the fictional `` Hundred Acre Wood '' was in reality Five Hundred Acre Wood ; Galleon 's Leap was inspired by the prominent hilltop of Gill 's Lap
, while a clump of trees just north of Gill 's Lap became Christopher Robin 's The Enchanted Place because no - one had ever been able to count whether there
were sixty - three or sixty - four trees in the circle . The landscapes depicted in E.H. Shepard 's illustrations for the Winnie - the - Pooh books were
directly inspired by the distinctive landscape of Ashdown Forest , with its high , open heathlands of heather , gorse , bracken and silver birch punctuated by
hilltop clumps of pine trees . Many of Shepard 's illustrations can be matched to actual views , allowing for a degree of artistic licence . Shepard 's sketches
of pine trees and other forest scenes are held at the Victoria and Albert Museum in London . The game of Poohsticks was originally played by Christopher Milne
on a footbridge across a tributary of the River Medway in Posingford Wood , close to Cotchford Farm .
</item 9>

<item 10>
New Earswick
072380 ° W ﻿ / 53.992020 ; - 1.072380 New Earswick is a model village and civil parish in the unitary authority of City of York in North Yorkshire , England ,
near the River Foss , north of York and south of Haxby . According to the 2001 census the parish had a population of 2,812 , reducing to 2,737 at the 2011
Census . Before 1996 it had been part of the Ryedale district . Contents ( hide ) 1 History 2 Governance 3 Community 4 Geography 5 Economy 6 Transport 7
Education 8 Religious sites 9 Sport 10 Gallery 11 References 12 External links History ( edit ) The village of New Earswick was built as a genuine mixed
community . There was housing for both workers and managers , in a green setting with gardens for each home with its own 2 fruit trees . It was founded by the
York philanthropist , Joseph Rowntree , who was quoted as saying , `` I do not want to establish communities bearing the stamp of charity but rather of rightly
ordered and self governing communities '' .
</item 10>

<item 11>
New Earswick
The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree
Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
The village had contemporaries such as Bournville , Saltaire , Port Sunlight and others . This was in sharp contrast to the slums that had developed in York and
other cities during the previous century , the deprivation of which had been revealed in Seebohm Rowntree 's report of 1901 , entitled Poverty : a study of town
life . It revealed appalling statistics of dark , overcrowded and insanitary housing . As a result of the report , Joseph Rowntree 's conviction that it must be
possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the
north of the centre of York .
</item 11>

<item 12>
New Earswick
There never has been , although the Sports Club obtained a drink 's license in the 1980s . Governance ( edit ) New Earswick is part of the Huntington & New
Earswick Ward of the City of York Council . As of 2010 it is represented by Keith Hyman , Keith Orrel and Carol Runciman who are all members of the local
Liberal Democrat Party . A Parish Council was created in 1934 consisting of ten elected councillors and a clerk . Community ( edit ) There is a local community
centre , the Folk Hall , which hosts activities such as keep - fit , yoga , snooker , and a junior youth club . New Earswick has recreational facilities ,
including a swimming pool ( due for closure without public consultation ) , tennis courts and football , rugby and cricket pitches at the New Earswick Sports
and Social Club . There were two open access play areas close to the Folk Hall , including a hard surface play area which have recently been bulldozed for a
development of houses .
</item 12>

<item 13>
Sir Gawain and the Green Knight
As J.R.R. Tolkien and E.V. Gordon , after reviewing the text 's allusions , style , and themes , concluded in 1925 : He was a man of serious and devout mind ,
though not without humour ; he had an interest in theology , and some knowledge of it , though an amateur knowledge perhaps , rather than a professional ; he
had Latin and French and was well enough read in French books , both romantic and instructive ; but his home was in the West Midlands of England ; so much his
language shows , and his metre , and his scenery . The most commonly suggested candidate for authorship is John Massey of Cotton , Cheshire . He is known to
have lived in the dialect region of the Pearl Poet and is thought to have written the poem St. Erkenwald , which some scholars argue bears stylistic
similarities to Gawain . St. Erkenwald , however , has been dated by some scholars to a time outside the Gawain poet 's era . Thus , ascribing authorship to
John Massey is still controversial and most critics consider the Gawain poet an unknown .
</item 13>

<item 14>
New Earswick
Jump up ^ `` New Earswick All Blacks '' . Archived from the original on 16 January 2008 . Jump up ^ Havard , Jane ( 1992 ) . A Bit On The Side . Menoshire . p.
1 . ISBN 0947981667 . External links ( edit ) `` New Earswick , York '' . The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 .
</item 14>

<item 15>
New Earswick
The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=New_Earswick&oldid=826057861 ''
Categories : Model villages Villages and areas in the City of York Civil parishes in North Yorkshire Rowntree family Hidden categories : All articles with dead
external links Articles with dead external links from November 2017 Articles with permanently dead external links Use British English from October 2013 Use dmy
dates from October 2013 Articles with OS grid coordinates Coordinates on Wikidata All articles with unsourced statements Articles with unsourced statements from
April 2013 Talk Contents About Wikipedia Cebuano Gaeilge Nederlands Polski Svenska Edit links This page was last edited on 16 February 2018 , at 23 : 16 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
Reading F.C.
A board meeting the following year decided that the move would not be possible , as `` there was no chance of a move to the ground near to the GWR railway
stations due to the actions of the Great Western Railway '' . The Madejski Stadium has been Reading 's home ground since 1998 In 1994 , the Taylor Report made
an all - seater stadium compulsory in the top two divisions ( the Premier League and the first division ) . Reading were champions of the second division in
1994 , and were promoted to the first division . Reading became subject to the Taylor requirements , though converting Elm Park to an all - seater stadium would
have been impractical . Instead , a location in Smallmead ( to the south of the town ) was identified as the site for a new stadium . The former council
landfill site was bought for £ 1 , with further conditions that the development of the stadium would include part - funding of the A33 relief road . Expansion
of the club 's home would also allow alternative commercial ventures ( particularly leisure facilities ) and shared use with other teams ( such as rugby union
clubs Richmond and London Irish ) .
</item 16>

<item 17>
Sir Gawain and the Green Knight
The parallels between this story and Gawain 's make this area a likely candidate for the journey . Gawain 's trek leads him directly into the centre of the
Pearl Poet 's dialect region , where the candidates for the locations of the Castle at Hautdesert and the Green Chapel stand . Hautdesert is thought to be in
the area of Swythamley in northwest Midland , as it lies in the writer 's dialect area and matches the topographical features described in the poem . The area
is also known to have housed all of the animals hunted by Bertilak ( deer , boar , fox ) in the 14th century . The Green Chapel is thought to be in either Lud
's Church or Wetton Mill , as these areas closely match the descriptions given by the author .
</item 17>

<item 18>
Factory
Historically significant factories ( edit ) Highland Park Ford plant , c. 1922 Venetian Arsenal Cromford Mill Lombe 's Mill Soho Manufactory Portsmouth Block
Mills Slater Mill Historic Site Lowell Mills Springfield Armory Harpers Ferry Armory Nasmyth , Gaskell and Company also called the Bridgewater Foundry Baldwin
Locomotive Works Highland Park Ford Plant Ford River Rouge Complex Hawthorne Works Siting the factory ( edit ) A factory worker in 1940s Fort Worth , Texas ,
United States . Before the advent of mass transportation , factories ' needs for ever - greater concentrations of laborers meant that they typically grew up in
an urban setting or fostered their own urbanization . Industrial slums developed , and reinforced their own development through the interactions between
factories , as when one factory 's output or waste - product became the raw materials of another factory ( preferably nearby ) . Canals and railways grew as
factories spread , each clustering around sources of cheap energy , available materials and / or mass markets . The exception proved the rule : even greenfield
factory sites such as Bournville , founded in a rural setting , developed its own housing and profited from convenient communications systems .
</item 18>

<item 19>
New Earswick
The catchement area for the secondary school is from the village itself , Huntington , The Groves and the villages of Haxby and Wigginton . Religious sites (
edit ) In 1914 the Anglican church of St. Andrew 's was built on the edge of the parish . The church was extended in 1939 to cater for the new housing in South
Huntington just across the River Foss . A Methodist chapel and meeting house for the Society of Friends were added later . St. Andrew 's Church is now part of
the ecclesiastical parish of Huntington and New Earswick . Sport ( edit ) New Earswick Cricket Club play at the recreation ground on White Rose Avenue . As of
2014 their two teams will play in Division 3 ( South ) and Division 4 ( Central ) of the York and District Senior Cricket League . The recreation ground is
shared with New Earswick All Blacks , an open age rugby league club that was founded in the 1980s and currently play in The Pennines Amateur Rugby League
competition , in 2013 / 4 , playing in the Championship ( the second tier ) .
</item 19>

<item 20>
New Earswick
There is a library based in the Integrated Children 's Centre at the local primary school , a doctor 's surgery and a range of shops , including two general
stores , a pet shop and Post Office . As of 2017 the Post Office is situated within the Folk Hall . The village has 36 allotments in two areas , Willow Bank and
Sleeper Path . In the 1960s , the Folk Hall was a live music venue featuring the likes of Procol Harum and Pink Floyd . Geography ( edit ) The River Foss runs
along the eastern boundary of New Earswick with the York to Scarborough Line running to the west . The Nestle factory and grounds mark the southern border with
the northern border being the A1237 York Outer Ring Road . The village was built using bricks from the brickworks on the outskirts of the village . From 1950
the brickyard was developed into a nature reserve . The reserve is the home of New Earswick Angling Club , which was formed in 1948 .
</item 20>
=== END ITEM id=d09cce72cf08149f ===

=== ITEM id=cc03f4ef13ee9d3e ===
Gold sentences and facts:
Sentence 0: Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13 August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000 feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 - foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire . The following week , he celebrated his 25th birthday . All charges were dismissed in exchange for him doing a performance in Central Park for children .
  Fact 0.0: Philippe Petit is French.
  Fact 0.1: Philippe Petit was born on 13 August 1949.
  Fact 0.2: Philippe Petit is a high-wire artist.
  Fact 0.3: Philippe Petit gained fame for his high-wire walk between the Twin Towers of the World Trade Center in New York City.
  Fact 0.4: Philippe Petit's Twin Towers walk took place on the morning of 7 August 1974.
  Fact 0.5: Philippe Petit made a high-wire walk between the Notre Dame cathedral in Paris in 1971.
  Fact 0.6: Philippe Petit's feat was unauthorized.
  Fact 0.7: Philippe Petit's feat took place 400 metres (1,000 feet) above the ground.
  Fact 0.8: Philippe Petit referred to the feat as 'le coup'.
  Fact 0.9: Philippe Petit rigged a 200-kilogram (440-pound) cable.
  Fact 0.10: Philippe Petit used a custom-made balancing pole.
  Fact 0.11: The balancing pole was 8 metres (30 feet) long.
  Fact 0.12: The balancing pole weighed 25 kilograms (55 pounds).
  Fact 0.13: Philippe Petit performed for 45 minutes.
  Fact 0.14: Philippe Petit made eight passes along the wire.
  Fact 0.15: Philippe Petit celebrated his 25th birthday the following week.
  Fact 0.16: All charges against Philippe Petit were dismissed.
  Fact 0.17: The charges were dismissed in exchange for Philippe Petit doing a performance in Central Park for children.

Retrieved items:
<item 1>
Philippe Petit
The Port Authority of New York and New Jersey gave Petit a lifetime pass to the Twin Towers ' Observation Deck . He autographed a steel beam close to the point
where he began his walk . Petit 's high - wire walk is credited with bringing the Twin Towers much needed attention and even affection , as they initially had
been unpopular . Critics such as historian Lewis Mumford had regarded them as ugly and utilitarian in design , and too large a development for the area . The
Port Authority was having trouble renting out all of the office space . Mordicai Gerstein wrote and illustrated a children 's book , The Man Who Walked Between
The Towers ( 2003 ) , which won a Caldecott Medal for his art . It was adapted and produced as an animated short film by the same title , directed by Michael
Sporn and released in 2005 , which won several awards . The documentary film Man on Wire ( 2008 ) by UK director James Marsh is about Petit and his 1974 WTC
performance ; it won both the World Cinema Jury and Audience awards at the Sundance Film Festival 2008 .
</item 1>

<item 2>
Philippe Petit
I learned the backward somersault , the front somersault , the unicycle , the bicycle , the chair on the wire , jumping through hoops . But I thought , `` What
is the big deal here ? It looks almost ugly . '' So I started to discard those tricks and to reinvent my art . In June 1971 , Petit secretly installed a cable
between the two towers of Notre Dame de Paris . On the morning of June 26 , 1971 , he `` juggled balls '' and `` pranced back and forth '' as the crowd below
applauded . World Trade Center walk ( edit ) Before his Twin Towers walk , Petit was known to New Yorkers for his frequent tightrope - walking performances and
magic shows in the parks of New York , especially Washington Square Park . Petit 's most famous performance was in August 1974 , conducted on a wire between the
roofs of the Twin Towers of the World Trade Center in Manhattan , a quarter mile above the ground . He performed for 45 minutes , making eight passes along the
wire , during which he walked , danced , lay down on the wire , and saluted watchers from a kneeling position .
</item 2>

<item 3>
Philippe Petit
In planning for the Twin Towers walk , Petit had to learn how to accommodate such issues as the swaying of the high towers due to wind , which was part of their
design ; effects of wind and weather on the wire at that height , how to rig a 200 ft ( 61 m ) steel cable across the 138 ft ( 42 m ) gap between the towers (
at a height of 1,368 ft ( 417 m ) ) , and how to gain entry with his collaborators , first to scope out the conditions and lastly , to stage the project . They
had to get heavy equipment to the rooftops . He traveled to New York on numerous occasions to make first - hand observations . Since the towers were still under
construction , Petit and one of his collaborators , New York - based photographer Jim Moore , rented a helicopter to take aerial photographs of the buildings .
Jean - François and Jean - Louis helped him practice in a field in France , and accompanied him to take part in the final rigging of the project , as well as to
photograph it . Francis Brunn , a German juggler , provided financial support for the proposed project and its planning .
</item 3>

<item 4>
Philippe Petit
The New York Times . Retrieved 18 April 2008 . Combining the cunning of a second - story man with the nerve of an Evel Knievel , a French high - wire artist
sneaked past guards at the World Trade center , ran a cable between the tops of its twin towers and tightrope - walked across it yesterday morning . ^ Jump up
to : Marsh , James ( Director ) ( 2008 ) . Man on Wire ( Documentary ) . Jump up ^ Tomkins , Calvin , `` The Man Who Walks on Air , '' New Yorker Magazine ,
1999 , excerpted in Life Story , by David Remnick , Modern Library Paperback edition , 2001 . Jump up ^ `` Sneaky Juggler Has Ball Up In Sky At Notre Dame '' .
The Ogden - Standard Examiner ( AP story ) . June 27 , 1971 . p. 1 . Jump up ^ `` WGBH American Experience . New York : The Center of the World - PBS '' . Jump
up ^ Man On Wire DVD , `` Philippe Petit 's Sydney Harbor Bridge Crossing '' bonus feature .
</item 4>

<item 5>
Philippe Petit
Office workers , construction crews and policemen cheered him on . Planning ( edit ) Petit conceived his `` coup '' when he was 18 , when he first read about
the proposed construction of the Twin Towers and saw drawings of the project in a magazine , which he read while sitting at a dentist 's office in 1968 . Petit
was seized by the idea of performing there , and began collecting articles on the Towers whenever he could . What was called the `` artistic crime of the
century '' took Petit six years of planning , during which he learned everything he could about the buildings and their construction . In the same period , he
began to perform high wire walking at other famous places . Rigging his wire secretly , he performed as a combination of circus act and public display . In 1971
, he performed his first such walk between the towers of the cathedral of Notre Dame de Paris , while priests were simultaneously being ordained inside the
building . In 1973 , he walked a wire rigged between the two north pylons of the Sydney Harbour Bridge , in Sydney , Australia .
</item 5>

<item 6>
Philippe Petit
9 - 11 : Artists Respond feature entitled `` He Walks on Air 110 Stories High '' ( DC Comics , 2002 ) ISBN 978 - 1 - 56389 - 881 - 5 Ralph Keyes , Chancing It :
Why We Take Risks ( Little , Brown & Company , 1985 ) ISBN 0 - 316 - 49132 - 2 Angus K. Gillespie , Twin Towers : the Life of New York City 's World Trade
Center ( Rutgers University Press , 1999 ) ISBN 978 - 0 - 8135 - 2742 - 0 James Glanz and Eric Lipton , City in the Sky ( New York : Times Book , 2003 ) ISBN 0
- 8050 - 7691 - 3 Colum McCann , Let the Great World Spin ( New York : Random House , 2009 ) ISBN 978 - 0 - 8129 - 7399 - 0 Articles and interviews ( edit )
Rosenthal , Adam ( 1 September 2012 ) . `` Suspended Reading : Man on Wire , 9 / 11 and the Logic of the High - Wire . ''
</item 6>

<item 7>
Philippe Petit
Besides paying tribute to those who were killed , Petit also called for a rebuilding of the towers , promising that `` When the towers again twin - tickle the
clouds , I offer to walk again , to be the expression of the builders ' collective voice . Together , we will rejoice in an aerial song of victory . ''
Notwithstanding Petit 's wishes , the Twin Towers were eventually replaced by a different complex of buildings , thus precluding the possibility of Petit ( or
anyone else ) repeating a similar feat at the World Trade Center site . Legacy and honors ( edit ) James Park Morton Interfaith Award Streb Action Maverick
Award The Byrdcliffe Award Works and performances ( edit ) Major high - wire performances ( edit ) This section does not cite any sources . Please help improve
this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( August 2017 ) ( Learn how and when to remove this
template message ) Year Walk Location Notes 1971 Vallauris Vallauris , Alpes - Maritimes , France performance for artist Pablo Picasso 's 90th birthday Notre
Dame Cathedral Notre Dame Cathedral Paris ,
</item 7>

<item 8>
Philippe Petit
Among those who have associated with some of his projects are such artists as : Mikhail Baryshnikov , Werner Herzog , Annie Leibovitz , Miloš Forman , Volker
Schlöndorff , Twyla Tharp , Peter Beard , Marcel Marceau , Paul Auster , Paul Winter , Debra Winger , Robin Williams and Sting . Director James Signorelli
assisted with the creation of the book To Reach the Clouds ( 2002 ) , about the Twin Towers walk . In the book , Petit not only wrote about his spectacular feat
, and the events of his life which led up to it , but also expressed his feelings following the September 11 attacks during which the Twin Towers were destroyed
. He wrote that on that morning , `` My towers became our towers . I saw them collapse -- hurling , crushing thousands of lives . Disbelief preceded sorrow for
the obliteration of the buildings , perplexity descended before rage at the unbearable loss of life . ''
</item 8>

<item 9>
Philippe Petit
Philippe Petit - wikipedia Philippe Petit Jump to : navigation , search Philippe Petit Petit at the 81st Academy Awards in February 2009 ( 1949 - 08 - 13 ) 13
August 1949 ( age 68 ) Nemours , Seine - et - Marne , France Occupation High - wire artist Philippe Petit ( French pronunciation : ​ ( filip pəti ) ; born 13
August 1949 ) is a French high - wire artist who gained fame for his high - wire walk between the Twin Towers of the World Trade Center in New York City , on
the morning of August 7 , 1974 as well as his high wire walk between the Notre Dame cathedral in Paris , 1971 . For his unauthorized feat 400 metres ( 1,000
feet ) above the ground -- which he referred to as `` le coup '' -- he rigged a 200 - kilogram ( 440 - pound ) cable and used a custom - made 8 - metre ( 30 -
foot ) long , 25 - kilogram ( 55 - pound ) balancing pole . He performed for 45 minutes , making eight passes along the wire .
</item 9>

<item 10>
Philippe Petit
MSA - The Man Who Walked Between The Towers . Co-produced by Michael Sporn Animation and Weston Woods Studios Philippe Petit Signature visible in the 1980s
photos of Philippe Petit crossing the Twin Towers along with others Philippe Petit : The journey across the high wire , TED2012 , Filmed Mar 2012 , Posted May
2012 . Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=cc03f4ef13ee9d3e ===

=== ITEM id=6205246de02142b7 ===
Gold sentences and facts:
Sentence 0:  His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files" (1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
  Fact 0.0: The subject of this sentence portrayed Bret Maverick in the series Maverick from 1957 to 1962.
  Fact 0.1: The subject of this sentence portrayed Bret Maverick in the series Bret Maverick from 1981 to 1982.
  Fact 0.2: The subject of this sentence portrayed Jim Rockford in the series The Rockford Files from 1974 to 1980.
  Fact 0.3: The subject of this sentence portrayed Jim Egan in the series 8 Simple Rules from 2003 to 2005.
Sentence 1: The Notebook is a 2004 American romantic drama film directed by Nick Cassavetes and based on the 1996 novel of the same name by Nicholas Sparks.
  Fact 1.0: The Notebook is a 2004 film.
  Fact 1.1: The Notebook is an American romantic drama film.
  Fact 1.2: The Notebook was directed by Nick Cassavetes.
  Fact 1.3: The Notebook is based on a 1996 novel.
  Fact 1.4: The 1996 novel has the same name as the film The Notebook.
  Fact 1.5: The 1996 novel was written by Nicholas Sparks.

Retrieved items:
<item 1>
The New Maverick
The New Maverick is a 1978 made-for-TV movie based on the 1957 television series "Maverick", with James Garner as Bret Maverick, Charles Frank as newcomer
cousin Ben Maverick (son of Beau Maverick), Jack Kelly as Bart Maverick, and Susan Sullivan as Poker Alice Ivers.

 Garner had been 29 years old at the beginning of the original series and was 50 while filming "The New Maverick".

 The TV-movie was a pilot for the series "Young Maverick", which featured Frank and only lasted a few episodes.

 Directed by Hy Averback and written by Juanita Bartlett, the movie was filmed while Garner's series "The Rockford Files" was on hiatus.

 Garner would later star in "Bret Maverick", another attempt at a television series revival inspired by this TV-movie, for the 1981-82 season.
</item 1>

<item 2>
Mercury Rising
Mercury Rising is a 1998 American political action thriller film starring Bruce Willis and Alec Baldwin.

 Directed by Harold Becker, the movie is based on Ryne Douglas Pearson's 1996 novel originally published as "Simple Simon".

 Willis plays Art Jeffries, an undercover FBI agent who protects a 9-year-old boy with autism who is targeted by government assassins after he cracks a top
secret government code.
</item 2>

<item 3>
Cash McCall
Cash McCall is a 1960 American romantic drama film in Technicolor from Warner Bros., produced by Henry Blanke, directed by Joseph Pevney, that stars James
Garner and Natalie Wood.

 It is based upon the novel of the same name by Cameron Hawley about a man who buys moribund businesses in order to refurbish them and then sell them on at
considerable profit.

 The film's screenplay is by Lenore J. Coffee and Marion Hargrove.
</item 3>

<item 4>
Bride and Prejudice
Bride and Prejudice is a 2004 romantic drama film directed by Gurinder Chadha.

 The screenplay by Chadha and Paul Mayeda Berges is a Bollywood-style adaptation of "Pride and Prejudice" by Jane Austen.

 It was filmed primarily in English, with some Hindi and Punjabi dialogue.

 The film released in the United States on 11 February 2005 and was well received by critics.
</item 4>

<item 5>
Enamorada (film)
Enamorada ("Enamoured") is a 1946 Mexican drama film directed by Emilio Fernández and starring María Félix and Pedro Armendáriz.

 The film was remade in 1950 as "The Torch" with Armendáriz repeating his role alongside Paulette Goddard who was credited as an associate producer on the film.
</item 5>

<item 6>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 6>

<item 7>
Howard Rosenman
Howard Rosenman (born February 1, 1945), also known as Zvi Howard Rosenman, is an American producer and motion picture executive.

 He specializes in producing romantic comedy films and documentary films.

 Some of his most popular productions include "Father of the Bride" (1991) starring Steve Martin and Diane Keaton, Joss Whedon's "Buffy the Vampire Slayer"
(1992) and "The Family Man" (2000) starring Nicolas Cage.

 Rosenman's documentary film "" won the Peabody Award and the 1990 Academy Award for Best Documentary Feature; his film "The Celluloid Closet" also won the
Peabody Award.
</item 7>

<item 8>
James Garner filmography
(1969) with Walter Brennan, "Murphy's Romance" (1985) with Sally Field, "Sunset" (1988) with Bruce Willis, "Maverick" (1994) with Mel Gibson and Jodie Foster,
"Divine Secrets of the Ya-Ya Sisterhood" (2002), and "The Notebook" (2004) with Ryan Gosling and Rachel McAdams.

 His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files"
(1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
</item 8>

<item 9>
Hysterical Blindness (film)
Hysterical Blindness is a TV movie made for HBO, directed by Mira Nair and starring Gena Rowlands, Uma Thurman, Juliette Lewis and Ben Gazzara.

 The movie premiered on HBO on August 21, 2002 to good reviews.

 In 2003, Uma Thurman won a Golden Globe Award for her portrayal of Debby Miller.

 Ben Gazzara and Gena Rowlands also won Best Supporting Actor/Actress awards for their performances as Virginia Miller and Nick Piccolo at the 2003 Emmy Awards.
</item 9>

<item 10>
Old Boyfriends
Old Boyfriends is a 1979 American drama film directed by Joan Tewkesbury and written by Paul Schrader and Leonard Schrader.

 The film stars Talia Shire, Richard Jordan, Keith Carradine, John Belushi, John Houseman and Buck Henry.

 The film was released on April 13, 1979, by Embassy Pictures.
</item 10>

<item 11>
The Notebook
The Notebook is a 2004 American romantic drama film directed by Nick Cassavetes and based on the 1996 novel of the same name by Nicholas Sparks.

 The film stars Ryan Gosling and Rachel McAdams as a young couple who fall in love in the 1940s.

 Their story is narrated from the present day by an elderly man (portrayed by James Garner) telling the tale to a fellow nursing home resident (played by Gena
Rowlands, who is Cassavetes's mother).
</item 11>

<item 12>
Mister Buddwing
Mister Buddwing is a 1966 American film drama directed by Delbert Mann and starring James Garner.
</item 12>

<item 13>
In Country
In Country is a 1989 American drama film produced and directed by Norman Jewison, starring Bruce Willis and Emily Lloyd.

 The screenplay by Frank Pierson and Cynthia Cidre was based on the novel by Bobbie Ann Mason.

 The original music score was composed by James Horner.

 Willis earned a best supporting actor Golden Globe nomination for his role.
</item 13>

<item 14>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 14>

<item 15>
The Country Girl (1954 film)
The Country Girl is a 1954 American drama film directed by George Seaton and starring Bing Crosby, Grace Kelly, and William Holden.

 Adapted by George Seaton from Clifford Odets' 1950 play of the same name, the film is about an alcoholic has-been actor struggling with the one last chance
he's been given to resurrect his career.

 Seaton won the Academy Award for Best Writing, Adapted Screenplay.

 It was entered in the 1955 Cannes Film Festival.
</item 15>

<item 16>
Sleepless in Seattle
Sleepless in Seattle is a 1993 American romantic comedy-drama film directed and co-written by Nora Ephron, based on a story by Jeff Arch.

 It stars Tom Hanks and Meg Ryan, alongside a supporting cast featuring Bill Pullman, Ross Malinger, Rob Reiner, Rosie O'Donnell, Gaby Hoffmann, Victor Garber,
and Rita Wilson.

 The film was a critical and commercial success, grossing over $220 million worldwide.
</item 16>

<item 17>
Moonstruck
Moonstruck is a 1987 American romantic comedy film directed by Norman Jewison and written by John Patrick Shanley.

 It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother
(Nicolas Cage).

 Vincent Gardenia and Olympia Dukakis play supporting roles.
</item 17>

<item 18>
Sexual Life
Sexual Life is a 2005 comedy-drama, independent film written and directed by Ken Kwapis, who would go on to chronicle modern romantic life in the better-known
"He's Just Not That Into You" in 2009.

 Produced by Ken Aguado and distributed by Showtime Independent Films.

 Cast members include Azura Skye, Carla Gallo, Anne Heche, Elizabeth Banks, Tom Everett Scott, and Steven Weber.
</item 18>

<item 19>
James Garner filmography
The following is the filmography for American actor James Garner.

 Garner was known for prominent roles in films such as "Sayonara" (1957) with Marlon Brando, "Cash McCall" (1960) with Natalie Wood, "The Great Escape" (1963)
with Steve McQueen, "The Thrill of It All" (1963) with Doris Day, "Move Over, Darling" (1963) with Doris Day, "The Wheeler Dealers" (1963) with Lee Remick,
Paddy Chayevsky's "The Americanization of Emily" (1964) with Julie Andrews, "Hour of the Gun" (1967), "Marlowe" (1969) with Bruce Lee, "Support Your Local
Sheriff!

"
</item 19>

<item 20>
Milan (2004 film)
Milan is a 2004 romantic drama film released under Star Cinema, ABS-CBN Film Productions, Inc. in the Philippines.

 It stars Claudine Barretto and Piolo Pascual.

 It is a love story written by Raymond Lee, and under Olivia Lamasan's direction.

 The movie made more than P100 million in the box office.
</item 20>
=== END ITEM id=6205246de02142b7 ===

=== ITEM id=3f51f472132b611d ===
Gold sentences and facts:
Sentence 0: Ladies ' singles at the XXIII Olympic Winter Games Venue Gangneung Ice Arena Gangneung , South Korea Dates 21 -- 23 February Competitors 30 from 20 nations Winning score 239.57 Medalists 01 ! Alina Zagitova Olympic Athletes from Russia 02 ! Evgenia Medvedeva Olympic Athletes from Russia 03 ! Kaetlyn Osmond Canada ← 2014 2022 →
  Fact 0.0: The Ladies' singles event was held at the XXIII Olympic Winter Games.
  Fact 0.1: The Ladies' singles event was held at the Gangneung Ice Arena in Gangneung, South Korea.
  Fact 0.2: The Ladies' singles event was held on 21 to 23 February.
  Fact 0.3: The Ladies' singles event had 30 competitors from 20 nations.
  Fact 0.4: The winning score in the Ladies' singles event was 239.57.
  Fact 0.5: Alina Zagitova of Olympic Athletes from Russia was the first-place medalist.
  Fact 0.6: Evgenia Medvedeva of Olympic Athletes from Russia was the second-place medalist.
  Fact 0.7: Kaetlyn Osmond of Canada was the third-place medalist.
  Fact 0.8: The navigation links point to the previous event in 2014 and the next event in 2022.
Sentence 1: The ladies ' single figure skating competition of the 2018 Winter Olympics was held at the Gangneung Ice Arena in Gangneung , South Korea . The short program was held on 21 February , and the free skating was held on 23 February .
  Fact 1.0: The ladies' single figure skating competition was held at the 2018 Winter Olympics.
  Fact 1.1: The ladies' single figure skating competition was held at the Gangneung Ice Arena in Gangneung, South Korea.
  Fact 1.2: The short program was held on 21 February.
  Fact 1.3: The free skating was held on 23 February.

Retrieved items:
<item 1>
Figure skating at the 2018 Winter Olympics – Ladies' singles
90 35.90 33.00 8.32 8.04 8.18 8.25 8.46 0.00 21 8 Choi Da - bin South Korea 67.77 37.54 30.23 7.75 7.29 7.68 7.5 7.57 0.00 24 9 Mirai Nagasu United States 66.93
37.24 30.69 8.04 7.36 7.61 7.68 7.68 - 1.00 20 10 Karen Chen United States 65.90 33.53 32.37 8.07 7.89 8.14 8.11 8.25 0.00 22 11 Bradie Tennell United States
64.01 35.50 29.51 7.57 7.25 7.25 7.43 7.39 - 1.00 12 Maria Sotskova Olympic Athletes from Russia 63.86 31.47 33.
</item 1>

<item 2>
Figure skating at the 2018 Winter Olympics – Ladies' singles
25 55.13 52.12 6.50 6.29 6.61 6.54 6.64 - 1.00 19 Gabrielle Daleman Canada 103.56 45.81 61.75 8.00 7.64 7.39 7.93 7.64 - 4.00 16 20 Li Xiangning China 101.97
50.56 51.41 6.57 6.21 6.46 6.39 6.50 0.00 5 21 Emmi Peltonen Finland 101.86 46.41 56.45 7.14 6.79 7.00 7.07 7.29 - 1.00 8 22 Alexia Paganini Switzerland 101.00
50.94 50.06 6.43 6.00 6.29 6.32 6.25 0.00 23 Ivett Tóth Hungary 97.21 49.82 50.39 6.
</item 2>

<item 3>
Figure skating at the 2018 Winter Olympics – Ladies' singles
S. Classic Lombardia Trophy Autumn Classic Ondrej Nepela Trophy Nebelhorn Trophy Finlandia Trophy Minsk - Arena Ice Star Warsaw Cup Tallinn Trophy Golden Spin
of Zagreb Junior internationals ISU Junior Grand Prix Junior Grand Prix Final National championships Canada China Germany Japan Russia South Korea United States
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Figure_skating_at_the_2018_Winter_Olympics_ -- _Ladies % 27_singles&oldid = 827594424 '' Categories
: Figure skating at the 2018 Winter Olympics Women 's events at the 2018 Winter Olympics Talk Contents About Wikipedia Čeština Deutsch Français 한국어 Italiano
Magyar Nederlands Norsk Polski Português Română Русский Suomi Türkçe Українська 中文 7 more Edit links This page was last edited on 25 February 2018 , at 17 : 06
. About Wikipedia
</item 3>

<item 4>
Figure skating at the 2018 Winter Olympics – Ladies' singles
36 6.00 6.32 6.29 6.18 0.00 5 22 Maé - Bérénice Méité France 53.67 28.24 25.43 6.57 6.14 6.46 6.29 6.32 0.00 12 23 Ivett Tóth Hungary 53.22 27.60 25.62 6.54
6.18 6.43 6.39 6.50 0.00 14 24 Li Xiangning China 52.46 27.27 26.19 6.64 6.29 6.54 6.64 6.64 - 1.00 7 Did not advance to free skating 25 Larkyn Austman Canada
51.42 25.93 26.49 6.71 6.32 6.61 6.71 6.75 - 1.00 11 26 Diāna Ņikitina Latvia 51.12 26.35 24.
</item 4>

<item 5>
Figure skating at the 2018 Winter Olympics – Ladies' singles
33 21 121.38 10 14 Nicole Rajičová Slovakia 175.19 60.59 13 114.60 15 15 Gabrielle Daleman Canada 172.46 68.90 7 103.56 19 16 Loena Hendrickx Belgium 171.88
55.16 20 116.72 14 17 Kailani Craine Australia 168.61 56.77 16 111.84 16 18 Nicole Schott Germany 168.46 59.20 14 109.26 17 19 Maé - Bérénice Méité France
159.92 53.67 22 106.25 18 20 Emmi Peltonen Finland 157.14 55.28 18 101.86 21 21 Alexia Paganini Switzerland 156.26 55.26 19 101.00 22 22 Li Xiangning China
154.43 52.46 24 101.97 20 23 Ivett Tóth Hungary 150.43 53.
</item 5>

<item 6>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Pyeongchang 2018 Olympic Organizing Committee for the 2018 Winter Olympics . Retrieved 26 December 2017 . ^ Jump up to : `` Schedule '' . Retrieved 6 January
2018 . Jump up ^ Start list ^ Jump up to : Bieler , Des ; Janes , Chelsea ( 21 February 2018 ) . `` Alina Zagitova tops Russian teammate Evgenia Medvedeva 's
world - record short program score '' . The Washington Post . ISSN 0190 - 8286 . Retrieved 21 February 2018 . ^ Jump up to : `` Russia 's Zagitova beats
Medvedeva 's short program world record at Olympics '' . TASS. 21 February 2018 . Retrieved 21 February 2018 . Jump up ^ `` Qualification Systems for XXIII
Olympic Winter Games , PyeongChang 2018 , Figure skating '' . International Skating Union ( ISU ) . 17 May 2016 . Retrieved 20 January 2018 .
</item 6>

<item 7>
Figure skating at the 2018 Winter Olympics – Ladies' singles
86 31.47 33.39 8.46 8.21 8.21 8.46 8.39 - 1.00 30 13 Nicole Rajičová Slovakia 60.59 32.36 28.23 7.18 6.82 7.21 7.00 7.07 0.00 18 14 Nicole Schott Germany 59.20
31.62 27.58 6.96 6.61 7.07 6.86 6.96 0.00 17 15 Elizabet Tursynbayeva Kazakhstan 58.82 29.14 29.68 7.46 7.18 7.50 7.43 7.54 0.00 23 16 Kailani Craine Australia
56.77 30.36 26.41 6.61 6.32 6.71 6.57 6.79 0.00 13 17 Isadora Williams Brazil 55.74 29.83 25.
</item 7>

<item 8>
Figure skating at the 2018 Winter Olympics – Ladies' singles
12 26.35 24.77 6.29 5.93 6.18 6.32 6.25 0.00 27 Giada Russo Italy 50.88 25.90 25.98 6.57 6.25 6.50 6.54 6.61 - 1.00 15 28 Anita Östlund Sweden 49.14 25.35 23.79
6.14 5.82 5.93 5.93 5.93 0.00 6 29 Anna Khnychenkova Ukraine 47.59 26.66 22.93 5.86 5.54 5.61 5.82 5.82 - 2.00 30 Aiza Mambekova Kazakhstan 44.40 21.29 23.11
5.71 5.46 5.82 5.89 6.00 0.00 9 Notes : WR - World record TSS - Total Segment Score ; TES - Technical Element Score ;
</item 8>

<item 9>
Figure skating at the 2018 Winter Olympics – Ladies' singles
TES - Technical Element Score ; PCS - Program Component Score SS - Skating Skills ; TR - Transitions ; PE - Performance / Execution CH - Choreography ; IN -
Interpretation ; Ded - Deduction ; StN - Starting Number Free skating ( edit ) The free skating was held on 23 February . Pl . Name Nation TSS TES PCS SS TR PE
CH IN Ded StN Evgenia Medvedeva Olympic Athletes from Russia * 156.65 * 79.18 * 77.47 * 9.57 9.43 9.82 9.71 9.89 0.00 24 Alina Zagitova Olympic Athletes from
Russia * 156.65 * 81.62 * 75.03 * 9.32 9.21 9.61 9.29 9.46 0.00 22 Kaetlyn Osmond Canada 152.15 76.50 75.65 9.50 9.21 9.57 9.39 9.61 0.00 23 Satoko Miyahara
Japan 146.
</item 9>

<item 10>
Figure skating at the 2018 Winter Olympics – Ladies' singles
38 75.94 146.44 5 Carolina Kostner Italy 212.44 73.15 6 139.29 5 6 Kaori Sakamoto Japan 209.71 73.18 5 136.53 6 7 Choi Da - bin South Korea 199.26 67.77 8
131.49 8 8 Maria Sotskova Olympic Athletes from Russia 198.10 63.86 12 134.24 7 9 Bradie Tennell United States 192.35 64.01 11 128.34 9 10 Mirai Nagasu United
States 186.54 66.93 9 119.61 12 11 Karen Chen United States 185.65 65.90 10 119.75 11 12 Elizabet Tursynbayeva Kazakhstan 177.12 58.82 15 118.30 13 13 Kim Ha -
nul South Korea 175.71 54.33 21 121.38 10 14 Nicole Rajičová Slovakia 175.
</item 10>

<item 11>
Figure skating at the 2018 Winter Olympics – Ladies' singles
97 20 23 Ivett Tóth Hungary 150.43 53.22 23 97.21 23 24 Isadora Williams Brazil 144.18 55.74 17 88.44 24 Did not advance to free skating 25 Larkyn Austman
Canada N / A 51.42 25 N / A N / A 26 Diāna Ņikitina Latvia N / A 51.12 26 N / A N / A 27 Giada Russo Italy N / A 50.88 27 N / A N / A 28 Anita Östlund Sweden N
/ A 49.14 28 N / A N / A 29 Anna Khnychenkova Ukraine N / A 47.59 29 N / A N / A 30 Aiza Mambekova Kazakhstan N / A 44.40 30 N / A N / A References ( edit )
Jump up ^ `` Venues '' . www.pyeongchang2018.com/ . Pyeongchang 2018 Olympic Organizing Committee for the 2018 Winter Olympics .
</item 11>

<item 12>
Figure skating at the 2018 Winter Olympics – Ladies' singles
24 quotas were handed out during the 2017 World Figure Skating Championships and the remaining six were given out at the 2017 CS Nebelhorn Trophy . Each country
decided the entry of its teams , and athletes winning the quota were not necessarily granted the right to compete . All athletes competing must have met the
minimum total elements score , which does not include component scores . For the short program this was 20.00 and the free skate 36.00 . Schedule ( edit ) All
times are ( UTC + 9 ) . Date Time Round 21 February 10 : 00 Short program 23 February 10 : 00 Free skating Results ( edit ) Short program ( edit ) The short
program was held on 21 February . Pl . Name Nation TSS TES PCS SS TR PE CH IN Ded StN Alina Zagitova Olympic Athletes from Russia 82.92 WR 45.30 37.62 9.36 9.18
9.64 9.43 9.43 0.00 28 Evgenia Medvedeva Olympic Athletes from Russia 81.61 43.
</item 12>

<item 13>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy Hamill ( USA ) 1980 : Anett Pötzsch ( GDR ) 1984 : Katarina Witt ( GDR ) 1988 : Katarina Witt ( GDR )
1992 : Kristi Yamaguchi ( USA ) 1994 : Oksana Baiul ( UKR ) 1998 : Tara Lipinski ( USA ) 2002 : Sarah Hughes ( USA ) 2006 : Shizuka Arakawa ( JPN ) 2010 : Yuna
Kim ( KOR ) 2014 : Adelina Sotnikova ( RUS ) 2018 : Alina Zagitova ( OAR ) Record scores in figure skating Combined total ( Total ) Short program ( SP ) Free
skating ( FS ) Short dance ( SD ) Free dance ( FD ) Juniors ( J ) Men Total : Yuzuru Hanyu 330.43 SP : Yuzuru Hanyu 112.72 FS : Yuzuru Hanyu 223.
</item 13>

<item 14>
Figure skating at the 2018 Winter Olympics – Ladies' singles
17 May 2016 . Retrieved 20 January 2018 . Jump up ^ `` Extract from ISU Communication 2097 '' . www.iceskating.org.uk/ . National Ice Skating Association ( UK )
. Retrieved 20 January 2018 . Jump up ^ Short program results Jump up ^ Free skating results Jump up ^ Final results Olympic champions in figure skating --
Ladies ' singles 1908 : Madge Syers ( GBR ) 1920 : Magda Julin ( SWE ) 1924 : Herma Szabo ( AUT ) 1928 : Sonja Henie ( NOR ) 1932 : Sonja Henie ( NOR ) 1936 :
Sonja Henie ( NOR ) 1948 : Barbara Ann Scott ( CAN ) 1952 : Jeannette Altwegg ( GBR ) 1956 : Tenley Albright ( USA ) 1960 : Carol Heiss ( USA ) 1964 : Sjoukje
Dijkstra ( NED ) 1968 : Peggy Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy
</item 14>

<item 15>
Figure skating at the 2018 Winter Olympics – Ladies' singles
00 13 17 Isadora Williams Brazil 55.74 29.83 25.91 6.54 6.29 6.64 6.46 6.46 0.00 18 Emmi Peltonen Finland 55.28 28.48 27.80 7.00 6.64 6.96 7.07 7.07 - 1.00 10
19 Alexia Paganini Switzerland 55.26 29.99 25.27 6.39 6.14 6.39 6.39 6.29 0.00 8 20 Loena Hendrickx Belgium 55.16 27.79 27.37 7.04 6.64 6.82 6.82 6.89 0.00 16
21 Kim Ha - nul South Korea 54.33 29.41 24.92 6.36 6.00 6.32 6.29 6.18 0.
</item 15>

<item 16>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Figure skating at the 2018 Winter Olympics -- ladies ' singles - wikipedia Figure skating at the 2018 Winter Olympics -- ladies ' singles Jump to : navigation ,
search Ladies ' singles at the XXIII Olympic Winter Games Venue Gangneung Ice Arena Gangneung , South Korea Dates 21 -- 23 February Competitors 30 from 20
nations Winning score 239.57 Medalists 01 ! Alina Zagitova Olympic Athletes from Russia 02 ! Evgenia Medvedeva Olympic Athletes from Russia 03 ! Kaetlyn Osmond
Canada ← 2014 2022 → Figure skating at the 2018 Winter Olympics Qualification Singles men ladies Pairs mixed Ice dancing mixed Team event mixed The ladies '
single figure skating competition of the 2018 Winter Olympics was held at the Gangneung Ice Arena in Gangneung , South Korea . The short program was held on 21
February , and the free skating was held on 23 February .
</item 16>

<item 17>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Contents ( hide ) 1 Records 2 Qualification 3 Schedule 4 Results 4.1 Short program 4.2 Free skating 4.3 Overall 5 References Records ( edit ) See also : World
and Olympic records set at the 2018 Winter Olympics For a complete list of figure skating records , see list of highest scores in figure skating . The following
new best scores were set during this competition : Component Skaters Score Date Ref Short program Evgenia Medvedeva ( OAR ) 81.61 21 February 2018 Alina
Zagitova ( OAR ) 82.92 The Olympic Athletes from Russia set two subsequent world records in the short program on February 21 , with Evgenia Medvedeva scoring
81.61 and then Alina Zagitova scoring 82.92 ten minutes later . Qualification ( edit ) Main article : Figure skating at the 2018 Winter Olympics --
Qualification A total of 30 skaters qualified to compete in the event , with each country allowed to only enter a maximum of three .
</item 17>

<item 18>
Figure skating at the 2018 Winter Olympics – Ladies' singles
86 7.57 8.04 7.86 7.89 0.00 17 9 Bradie Tennell United States 128.34 65.41 62.93 7.93 7.68 7.79 7.93 8.00 0.00 15 10 Kim Ha - nul South Korea 121.38 67.03 54.35
6.96 6.46 7.00 6.68 6.86 0.00 11 Karen Chen United States 119.75 56.65 64.10 8.18 7.64 7.96 8.07 8.21 - 1.00 14 12 Mirai Nagasu United States 119.61 57.56 62.05
8.14 7.50 7.71 7.75 7.68 0.00 18 13 Elizabet Tursynbayeva Kazakhstan 118.30 60.50 58.80 7.39 7.11 7.
</item 18>

<item 19>
Figure skating at the 2018 Winter Olympics – Ladies' singles
61 43.19 38.42 9.54 9.39 9.71 9.68 9.71 0.00 25 Kaetlyn Osmond Canada 78.87 41.83 37.04 9.32 9.00 9.36 9.29 9.32 0.00 27 Satoko Miyahara Japan 75.94 40.25 35.69
8.96 8.75 9.00 8.86 9.04 0.00 26 5 Kaori Sakamoto Japan 73.18 40.36 32.82 8.43 7.96 8.29 8.18 8.18 0.00 19 6 Carolina Kostner Italy 73.15 35.06 38.09 9.46 9.32
9.54 9.61 9.68 0.00 29 7 Gabrielle Daleman Canada 68.90 35.90 33.00 8.32 8.
</item 19>

<item 20>
Figure skating at the 2018 Winter Olympics – Ladies' singles
21 49.82 50.39 6.32 6.29 6.21 6.39 6.29 - 3.00 6 24 Isadora Williams Brazil 88.44 38.39 51.05 6.43 6.18 6.36 6.43 6.50 - 1.00 12 * Evgenia Medvedeva finished at
higher place due to better program component score Overall ( edit ) The skaters were ranked according to their overall score . TP - Total points ; SP - Short
program ; FS - Free skating Rank Name Nation Total points SP FS 01 ! Alina Zagitova Olympic Athletes from Russia 239.57 82.92 156.65 02 ! Evgenia Medvedeva
Olympic Athletes from Russia 238.26 81.61 156.65 03 ! Kaetlyn Osmond Canada 231.02 78.87 152.15 Satoko Miyahara Japan 222.38 75.94 146.44 5 Carolina Kostner
Italy 212.
</item 20>
=== END ITEM id=3f51f472132b611d ===

=== ITEM id=446537d72f4b06fb ===
Gold sentences and facts:
Sentence 0: The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia on July 24–27.
  Fact 0.0: The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia.
  Fact 0.1: The 1997 European Athletics Junior Championships were held on July 24-27.
Sentence 1: Ljubljana (] , ] ; also known by other, historical names) is the capital and largest city of Slovenia.
  Fact 1.0: Ljubljana is the capital of Slovenia.
  Fact 1.1: Ljubljana is the largest city of Slovenia.
  Fact 1.2: Ljubljana is also known by other, historical names.

Retrieved items:
<item 1>
The European 10,000m Cup, organized annually by European Athletics since 1997, grew from the Iberian championships and was renamed in 2005. Track 10,000m races
cover 25 laps; the 1500m is a major Olympic middle-distance event. Charlottesville’s annual Bill Steers Men’s 4-Miler, held since 2004, promotes men’s health.
European under-20 championships evolved from junior games (1964, 1968)
</item 1>

<item 2>
Eliška Drahotová
Eliška Drahotová (] ; born 22 July 1995, Rumburk, Czech Republic) is a Czech athletics competitor in racewalking and road cycling, like her twin sister, Anežka.

 She won the bronze medal in the 2013 European Athletics Junior Championships, while her twin sister Anežka Drahotová took the gold.

 Her global debut in cycling also came that year at the 2013 UCI Road World Championships.

 There she placed 34th in the junior time trial.
</item 2>

<item 3>
1964 European Junior Games
The 1964 European Junior Games was the first edition of the biennial athletics competition for European athletes aged under twenty.

 It was an unofficial competition without sanction from the European Athletic Association.

 The event was held at the 10th-Anniversary Stadium in Warsaw, Poland.

 The competition eventually led to the creation of the European Athletics Junior Championships in 1970.
</item 3>

<item 4>
European 10,000m Cup
The European 10,000m Cup is an annual 10,000 metres race for European athletes which was first held in 1997.

 The competition is organised by the European Athletics Association and first began as the European 10000 Metres Challenge after the event was removed from the
European Cup programme.

 The competition has roots in the Iberian 10,000 metres Championships – a competition between Spanish and Portuguese athletes that was held between 1991 and
1996 – and the first five editions of the European 10000 Metres Challenge were held in the Iberian Peninsula.

 The event was first held under its current title in 2005.
</item 4>

<item 5>
Ivan Mustapić
Ivan Mustapić (born 9 July 1966 in Posušje, SR Bosnia and Herzegovina, SFR Yugoslavia) is a former Croatian javelin thrower.

 He competed for Croatia at the 1992 Summer Olympics.

 He was also Croatian national javelin throw champion four times.

 His personal best throw was 82.70 metres, achieved in 1992.

 He competed at the World Championships in Athletics on three occasions, having his best finish (20th) in 1993.
</item 5>

<item 6>
Athletics at the 2002 Asian Games
Athletics was contested from October 7 to October 14 at the 2002 Asian Games in Busan Asiad Main Stadium, Busan, South Korea.

 A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.

 Afghanistan, Bhutan, Brunei, Laos and Maldives were the only nations without a representative in the events.
</item 6>

<item 7>
Amela Terzić
Amela Terzić (Serbian Cyrillic: Амела Терзић, born 2 January 1993 in Priboj, FR Yugoslavia) is a Serbian middle-distance runner.

 She won two gold medals at 2011 European Athletics Junior Championships in Tallinn and was the junior champion at the 2012 European Cross Country
Championships.

 She has also been a medallist in the 1500 metres at the World Junior and World Youth Championships and a gold medalist at the 2013 European U23 Championship.
</item 7>

<item 8>
2015 European Athletics Junior Championships
The 2015 European Athletics Junior Championships were the 23rd edition of the biennial European U20 athletics championships.

 They were held in Eskilstuna, Sweden from 16 July to 19 July.
</item 8>

<item 9>
1982 Donnay Indoor Championships
The 1982 Donnay Indoor Championships was a men's tennis tournament played on indoor carpet courts in Brussels in Belgium the event was part of the 1982 Volvo
Grand Prix.

 The tournament was held from 8 March through 14 March 1982.

 Third-seeded Vitas Gerulaitis won the singles title.
</item 9>

<item 10>
1968 European Junior Games
The 1968 European Junior Games was the third edition of the biennial athletics competition for European athletes aged under twenty.

 It was the final edition of the competition under that name and was succeeded by the European Athletics Junior Championships in 1970.

 The event was held in Leipzig, part of the German Democratic Republic at that time.

 The competition was mainly between Eastern European countries, with Belgium, Austria, Netherlands and Greece being present from the west.
</item 10>

<item 11>
1976 Italian Open (tennis)
The 1976 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the 1976 Commercial Union Assurance Grand Prix while the women's tournament was part of the 1976 Virginia Slims World
Championship Series.

 The tournament was held from May 23 through May 30, 1976.

 The singles titles were won by Third-seeded Adriano Panatta and Mima Jaušovec.

 In his first-round match Panatta survived 11 match points against Kim Warwick.
</item 11>

<item 12>
1989 Volvo International – Doubles
Jorge Lozano and Todd Witsken were the defending champions but did not compete that year.
</item 12>

<item 13>
Joris Keizer
Joris Gerhard Keizer (born 26 January 1979, in Hengelo) is a retired butterfly swimmer from the Netherlands, who competed for his native country at two
consecutive Summer Olympics, starting in 2000 in Sydney, Australia.

 There he was eliminated in the semifinals of the 100m butterfly, and finished in fourth place with the men's 4×100 medley relay team.

 A year earlier, Keizer won the bronze medal in the 50m butterfly at the 1999 FINA Short Course World Championships.

 He retired from the sport after a disappointing appearance at the 2004 Summer Olympics in Athens, Greece.
</item 13>

<item 14>
Ljubljana
Ljubljana (] , ] ; also known by other, historical names) is the capital and largest city of Slovenia.

 It has been the cultural, educational, economic, political, and administrative center of independent Slovenia since 1991.

 Its central geographic location within Slovenia, transport connections, concentration of industry, scientific and research institutions, and cultural tradition
are contributing factors to its leading position.
</item 14>

<item 15>
1990 Stockholm Open – Doubles
Jorge Lozano and Todd Witsken were the defending champions, but lost in the quarterfinals this year.
</item 15>

<item 16>
1999 Croatian Bol Ladies Open – Doubles
The 1999 Croatian Bol Ladies Open – Doubles was the doubles event of the sixth edition of the Croatian Bol Ladies Open, a WTA Tier IV tournament and the most
prestigious women's tennis tournament held in Croatia.

 Laura Montalvo and Paola Suárez were the defending champions, Montalvo having won the last three doubles competitions in Bol, but neither competed this year.
</item 16>

<item 17>
1994 Athens International – Doubles
Horacio de la Peña and Jorge Lozano were the defending champions, but did not participate this year.
</item 17>

<item 18>
1997 European Athletics Junior Championships
The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia on July 24–27.
</item 18>

<item 19>
1996 IPB Czech Indoor – Doubles
Jonas Björkman and Javier Frana was the defending champions but did not compete that year.
</item 19>

<item 20>
European Athletics U20 Championships
The European Athletics U20 Championships (formerly named the European Athletics Junior Championships up to 2015) are the European championships for athletes who
are 19 years of age or under, which is the age range recognised by the IAAF as junior athletes.

 The event is currently organized by the European Athletic Association.
</item 20>
=== END ITEM id=446537d72f4b06fb ===
