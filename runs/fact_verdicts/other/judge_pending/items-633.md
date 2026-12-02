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

=== ITEM id=ecfbc23f7857a444 ===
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
New Earswick - wikipedia New Earswick Jump to : navigation , search New Earswick New Earswick New Earswick shown within North Yorkshire Population 2,737 ( 2011
) OS grid reference SE609555 Civil parish New Earswick Unitary authority City of York Ceremonial county North Yorkshire Region Yorkshire and the Humber Country
England Sovereign state United Kingdom Post town YORK Postcode district YO32 Dialling code 01904 Police North Yorkshire Fire North Yorkshire Ambulance Yorkshire
EU Parliament Yorkshire and the Humber UK Parliament York Outer List of places UK England Yorkshire 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N
1.072380 ° W ﻿ / 53.992020 ; - 1.072380 Coordinates : 53 ° 59 ′ 31 '' N 1 ° 04 ′ 21 '' W ﻿ / ﻿ 53.992020 ° N 1.072380 ° W ﻿ / 53.992020 ; - 1.
</item 1>

<item 2>
New Earswick
The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for
its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City . The building of New Earswick created a balanced village community
where rents were kept low , but still represented a modest commercial return on the capital invested . Houses were open to any working people , not just
Rowntree employees . The village was to be a demonstration of good practice . The Trust Deed of the Joseph Rowntree Village Trust , which was set up in 1904 to
build and manage New Earswick , safeguarded generous open green space . All the grass verges were planted with trees after which almost all the roads are named
. The village was built with bricks that were made in the brickworks on the outskirts of New Earswick . From 1950 the brickyard , which closed down in the 1930s
, was developed into a nature reserve . Due to their religious beliefs , The Rowntree family decreed there would not be a public house in the village .
</item 2>

<item 3>
New Earswick
Economy ( edit ) Unlike the villages of Port Sunlight , Saltaire and Bournville the village was not designed specifically for the workforce of the nearby Joseph
Rowntree Cocoa Works although some do earn their living at the factory which was taken over by Swiss firm , Nestle . Transport ( edit ) Transdev York operate a
bus service that stops in the village as part of the Askham Bar to Clifton Moor route . First Group operate two bus services that stop in the village as part of
the Wigginton to Acomb and Haxby to York City Centre routes . New Earswick was served by Earswick railway station on the York to Beverley Line between 1847 and
1965 . Education ( edit ) There are both primary and secondary schools in New Earswick . New Earswick Primary School was built in 1912 . The primary school is
one of eight Integrated Children 's Centres in York . Joseph Rowntree School is a secondary school and was built in 1941 . In 2006 , the Joseph Rowntree School
secured £ 27million for a complete rebuild that was completed in late 2009 .
</item 3>

<item 4>
New Earswick
There is a library based in the Integrated Children 's Centre at the local primary school , a doctor 's surgery and a range of shops , including two general
stores , a pet shop and Post Office . As of 2017 the Post Office is situated within the Folk Hall . The village has 36 allotments in two areas , Willow Bank and
Sleeper Path . In the 1960s , the Folk Hall was a live music venue featuring the likes of Procol Harum and Pink Floyd . Geography ( edit ) The River Foss runs
along the eastern boundary of New Earswick with the York to Scarborough Line running to the west . The Nestle factory and grounds mark the southern border with
the northern border being the A1237 York Outer Ring Road . The village was built using bricks from the brickworks on the outskirts of the village . From 1950
the brickyard was developed into a nature reserve . The reserve is the home of New Earswick Angling Club , which was formed in 1948 .
</item 4>

<item 5>
New Earswick
Steve Webster , 10 times FIM Sidecar World Championships , world champion was born and raised in the village. . Gallery ( edit ) Views of New Earswick The Folk
Hall in New Earswick White Rose Avenue in New Earswick Westfield Beck behind housing on the west of New Earswick References ( edit ) Jump up ^ `` Civil Parish
population 2011 '' . Neighbourhood Statistics . Office for National Statistics . Retrieved 19 February 2016 . Jump up ^ `` Village History '' . Retrieved 12
December 2010 . Jump up ^ `` Village planning '' . Retrieved 12 December 2010 . Jump up ^ `` New Earswick : a village of new ideas '' . BBC . Retrieved 29 March
2014 . Jump up ^ `` Couoncillors '' . Retrieved 12 December 2010 . ^ Jump up to : `` Village Information '' ( PDF ) . Archived from the original ( PDF ) on 4
October 2013 . Retrieved 12 December 2010 .
</item 5>

<item 6>
New Earswick
Jump up ^ `` New Earswick All Blacks '' . Archived from the original on 16 January 2008 . Jump up ^ Havard , Jane ( 1992 ) . A Bit On The Side . Menoshire . p.
1 . ISBN 0947981667 . External links ( edit ) `` New Earswick , York '' . The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 .
</item 6>

<item 7>
New Earswick
072380 ° W ﻿ / 53.992020 ; - 1.072380 New Earswick is a model village and civil parish in the unitary authority of City of York in North Yorkshire , England ,
near the River Foss , north of York and south of Haxby . According to the 2001 census the parish had a population of 2,812 , reducing to 2,737 at the 2011
Census . Before 1996 it had been part of the Ryedale district . Contents ( hide ) 1 History 2 Governance 3 Community 4 Geography 5 Economy 6 Transport 7
Education 8 Religious sites 9 Sport 10 Gallery 11 References 12 External links History ( edit ) The village of New Earswick was built as a genuine mixed
community . There was housing for both workers and managers , in a green setting with gardens for each home with its own 2 fruit trees . It was founded by the
York philanthropist , Joseph Rowntree , who was quoted as saying , `` I do not want to establish communities bearing the stamp of charity but rather of rightly
ordered and self governing communities '' .
</item 7>

<item 8>
New Earswick
The Joseph Rowntree Housing Trust . Retrieved 4 March 2017 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=New_Earswick&oldid=826057861 ''
Categories : Model villages Villages and areas in the City of York Civil parishes in North Yorkshire Rowntree family Hidden categories : All articles with dead
external links Articles with dead external links from November 2017 Articles with permanently dead external links Use British English from October 2013 Use dmy
dates from October 2013 Articles with OS grid coordinates Coordinates on Wikidata All articles with unsourced statements Articles with unsourced statements from
April 2013 Talk Contents About Wikipedia Cebuano Gaeilge Nederlands Polski Svenska Edit links This page was last edited on 16 February 2018 , at 23 : 16 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 8>

<item 9>
New Earswick
There never has been , although the Sports Club obtained a drink 's license in the 1980s . Governance ( edit ) New Earswick is part of the Huntington & New
Earswick Ward of the City of York Council . As of 2010 it is represented by Keith Hyman , Keith Orrel and Carol Runciman who are all members of the local
Liberal Democrat Party . A Parish Council was created in 1934 consisting of ten elected councillors and a clerk . Community ( edit ) There is a local community
centre , the Folk Hall , which hosts activities such as keep - fit , yoga , snooker , and a junior youth club . New Earswick has recreational facilities ,
including a swimming pool ( due for closure without public consultation ) , tennis courts and football , rugby and cricket pitches at the New Earswick Sports
and Social Club . There were two open access play areas close to the Folk Hall , including a hard surface play area which have recently been bulldozed for a
development of houses .
</item 9>

<item 10>
New Earswick
The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree
Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
The village had contemporaries such as Bournville , Saltaire , Port Sunlight and others . This was in sharp contrast to the slums that had developed in York and
other cities during the previous century , the deprivation of which had been revealed in Seebohm Rowntree 's report of 1901 , entitled Poverty : a study of town
life . It revealed appalling statistics of dark , overcrowded and insanitary housing . As a result of the report , Joseph Rowntree 's conviction that it must be
possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the
north of the centre of York .
</item 10>
=== END ITEM id=ecfbc23f7857a444 ===

=== ITEM id=950af4a975a3a3db ===
Gold sentences and facts:
Sentence 0: `` It Ai n't Me '' is a song by Norwegian DJ Kygo and American singer Selena Gomez . It was released by Interscope Records , Sony and Ultra on 17 February 2017 as the lead single from Kygo 's first EP , Stargazing . The song was written by Kygo , Gomez , Andrew Watt , Brian Lee and Ali Tamposi . It was produced by Kygo , Watt , Ben Rice and Louis Bell . A dance - pop , electropop and tropical house song , `` It Ai n't Me '' comprises an acoustic guitar line , and a build - drop arrangement in its chorus featuring pulsing piano notes , bass , synthesizers , finger - snap claps and pan flute melodies . Gomez sings the track in a husky tone , while in the chorus her vocals are reduced to recurring syllables . The lyrics are nostalgic and narrate a past relationship ruined by alcoholism and partying too often .
  Fact 0.0: 'It Ai n't Me' is a song by Norwegian DJ Kygo and American singer Selena Gomez.
  Fact 0.1: 'It Ai n't Me' was released by Interscope Records, Sony and Ultra on 17 February 2017.
  Fact 0.2: 'It Ai n't Me' was the lead single from Kygo's first EP, Stargazing.
  Fact 0.3: 'It Ai n't Me' was written by Kygo, Selena Gomez, Andrew Watt, Brian Lee and Ali Tamposi.
  Fact 0.4: 'It Ai n't Me' was produced by Kygo, Andrew Watt, Ben Rice and Louis Bell.
  Fact 0.5: 'It Ai n't Me' is a dance-pop, electropop and tropical house song.
  Fact 0.6: 'It Ai n't Me' comprises an acoustic guitar line.
  Fact 0.7: 'It Ai n't Me' has a build-drop arrangement in its chorus.
  Fact 0.8: The chorus of 'It Ai n't Me' features pulsing piano notes, bass, synthesizers, finger-snap claps and pan flute melodies.
  Fact 0.9: Selena Gomez sings the track in a husky tone.
  Fact 0.10: In the chorus of 'It Ai n't Me', Selena Gomez's vocals are reduced to recurring syllables.
  Fact 0.11: The lyrics of 'It Ai n't Me' are nostalgic.
  Fact 0.12: The lyrics of 'It Ai n't Me' narrate a past relationship ruined by alcoholism and partying too often.

Retrieved items:
<item 1>
It Ain't Me
The song carries a calm tone and a drop common in tropical house music , but is complimented by an equal measure of electronic and pop rock elements . The track
starts with a folk - like acoustic guitar riff . It is followed immediately by Gomez singing the first verse in a husky tone . As the song develops , a steady
bass and synthesizers are heard . The production is subtle and varied with finger snaps sometimes being louder than the kick drum , and the guitar riff and
piano notes alternating in and out . In the chorus , Gomez is accompanied by background vocals that pertain to the sound of a choir . `` It Ai n't Me '' A 21 -
second sound sample from `` It Ai n't Me '' featuring the chorus to the start of the drop which Gomez sings accompanied by backing vocals , piano notes , a
guitar riff , and vocal effects . Problems playing this file ? See media help . The chorus has a new melodic arrangement and a crescendo . It is ensued by chord
- buoyed builds and drops comprising finger snaps and pan flute melodies . The same synthesizers from the verses are repeated with a piano in the background .
</item 1>

<item 2>
It Ain't Me
It also reached the top 10 in Italy , Spain , the United Kingdom and the United States . Contents ( hide ) 1 Writing and recording 2 Music and lyrics 3 Release
4 Critical reception 5 Chart performance 6 Music video 7 Usage in media 8 Track listing 9 Credits and personnel 10 Charts 10.1 Weekly charts 10.2 Year - end
charts 11 Certifications 12 Release history 13 References 14 External links Writing and Recording ( edit ) The lyrics of `` It Ai n't Me '' were written by
Andrew Watt , Brian Lee and Ali Tamposi . With Watt previously working with Kygo , the DJ 's manager Myles Shear contacted Watt for a session with Kygo which
Watt also facilitated for Lee and Tamposi . During their session for `` It Ai n't Me '' , they initially found the track very poor , but were trying to salvage
it . Kygo and Shear suggested that they continue working on the song .
</item 2>

<item 3>
It Ain't Me
The same synthesizers from the verses are repeated with a piano in the background . Gomez 's vocals in the drop are reduced to syllables from her verses such as
a recurring `` whiskey neat '' and are accompanied by percussion instruments . `` It Ai n't Me '' is a breakup song with a theme of nostalgia . The lyrics are
about standing up for yourself in the face of a toxic relationship . Gomez narrates the regret of a previous relationship ruined by her former lover 's habits
of drinking and partying too often . The lyrics specifically address alcohol abuse , a type of alcoholism . Tamposi explained that `` It Ai n't Me '' is about a
woman finding the strength to walk away from a toxic relationship despite the pressure she receives from society to stand by her man . Although the lyrics are
sombre , the song has a distinctly uplifting and empowering sound . Release ( edit ) In early February 2017 , `` It Ai n't Me '' was registered on the American
Society of Composers , Authors and Publishers ( ASCAP ) database . Gomez first teased the single with two Instagram stories on 3 February 2017 .
</item 3>

<item 4>
It Ain't Me
'' Featured singles `` I Want You to Know '' `` We Do n't Talk Anymore '' `` Hands '' `` Trust Nobody '' Promotional singles `` Tell Me Something I Do n't Know
'' `` Magic '' `` Whoa Oh ! '' ( remix ) `` Send It On '' `` Shake It Up '' `` Me & the Rhythm '' Other charted songs `` One and the Same '' `` Birthday '' ``
Stars Dance '' `` Sober '' `` Me & My Girls '' Other songs `` Like a Champion '' `` Forget Forever '' `` Revival '' `` Only You '' Concert tours Stars Dance
Tour Revival Tour Related articles Selena Gomez & the Scene Francia Raisa Retrieved from ``
https://en.wikipedia.org/w/index.php?title=It_Ain%27t_Me&oldid=837863799 '' Categories : 2017 singles 2017 songs Kygo songs Selena Gomez songs Sony Music
Entertainment singles Songs written by Kygo Songs written by Selena Gomez Songs written by Ali Tamposi Ultra Music singles Number - one singles in Norway Songs
written by Andrew Watt ( musician ) Songs written by Brian Lee ( songwriter ) Songs about alcohol Tropical house songs Interscope Records singles Hidden
categories :
</item 4>

<item 5>
It Ain't Me
by Brian Lee ( songwriter ) Songs about alcohol Tropical house songs Interscope Records singles Hidden categories : CS1 Norwegian - language sources ( no )
Pages containing links to subscription - only content CS1 French - language sources ( fr ) CS1 Spanish - language sources ( es ) CS1 Japanese - language sources
( ja ) CS1 Turkish - language sources ( tr ) CS1 German - language sources ( de ) CS1 Italian - language sources ( it ) CS1 Polish - language sources ( pl ) CS1
Swedish - language sources ( sv ) CS1 Portuguese - language sources ( pt ) All articles lacking reliable references Articles lacking reliable references from
January 2017 Use dmy dates from February 2017 Music infoboxes with deprecated parameters Articles with hAudio microformats Pages using div col with deprecated
parameters Singlechart usages for Australia Singlechart usages for Austria Singlechart usages for Flanders Singlechart usages for Wallonia Singlechart usages
for Billboardcanadachrtop40 Singlechart called without song Singlechart usages for Billboardcanadahotac Singlechart usages for Czech Republic Singlechart called
without artist Singlechart usages for Czechdigital Singlechart usages for Denmark Singlechart usages for Finland Singlechart usages
</item 5>

<item 6>
It Ain't Me
hollywoodlife.com. 24 April 2017 . Retrieved 26 April 2017 . Jump up ^ `` The Bold Type Official Music Guide Season 1 '' . Freeform . Retrieved September 7 ,
2017 . ^ Jump up to : `` It Ai n't Me -- Single by Kygo & Selena Gomez on Apple Music '' . iTunes , Apple Music . February 17 , 2017 . ^ Jump up to : `` It Ai
n't Me ( Tiësto 's AFTR : HRS Remix ) -- Single by Kygo & Selena Gomez on Apple Music '' . iTunes , Apple Music . April 7 , 2017 . Jump up ^ `` It Ai n't Me ''
( in French ) . Qobuz . Retrieved 19 February 2017 . Jump up ^ `` Australian-charts.com -- Kygo & Selena Gomez -- It Ai n't Me '' . ARIA Top 50 Singles .
Retrieved 10 March 2017 .
</item 6>

<item 7>
It Ain't Me
For the Bob Dylan song , see It Ai n't Me , Babe . `` It Ai n't Me '' Single by Kygo and Selena Gomez from the EP Stargazing Released 17 February 2017 Format
Digital download Recorded 2016 Genre Dance - pop electropop tropical house Length 3 : 40 Label Interscope Sony Ultra Songwriter ( s ) Kyrre Gørvell - Dahll
Selena Gomez Andrew Wotman Brian Lee Ali Tamposi Producer ( s ) Kygo Andrew Watt Ben Rice Louis Bell Kygo singles chronology `` Carry Me '' ( 2016 ) `` It Ai
n't Me '' ( 2017 ) `` First Time '' ( 2017 ) Selena Gomez singles chronology `` Trust Nobody '' ( 2016 ) Trust Nobody 2016 `` It Ai n't Me '' ( 2017 ) It Ai n't
Me2017 `` Bad Liar '' ( 2017 ) Bad Liar 2017 Music video `` It Ai n't Me '' on YouTube `` It Ai n't Me '' is a song by Norwegian DJ Kygo and American singer
Selena Gomez .
</item 7>

<item 8>
It Ain't Me
Usage in Media ( edit ) The song is featured in tenth episode of the television series The Bold Type . Track listing ( edit ) Digital download `` It Ai n't Me
'' -- 3 : 40 Digital download -- Tiësto 's AFTR : HRS Remix `` It Ai n't Me '' ( Tiësto 's AFTR : HRS Remix ) -- 3 : 12 Credits and personnel ( edit ) Credits
adapted from Qobuz . Kygo -- composer , producer Selena Gomez -- composer , vocals Andrew Watt -- guitar , producer , vocal producer , composer , songwriter
Brian Lee -- composer , songwriter Ali Tamposi -- composer , songwriter Tom Coyne -- mastering engineer Serban Ghenea -- mixing engineer Ben Rice -- vocal
producer Louis Bell -- vocal producer Charts ( edit ) Weekly charts ( edit ) Chart ( 2017 ) Peak position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 )
Belgium ( Ultratop 50 Flanders ) Belgium ( Ultratop 50 Wallonia ) Canada ( Canadian Hot 100 ) Canada CHR / Top 40 ( Billboard ) Canada Hot AC ( Billboard ) 6
Colombia ( Monitor Latino Anglo ) Croatia ( HRT ) Czech Republic (
</item 8>

<item 9>
It Ain't Me
It Ai n't Me - wikipedia It Ai n't Me Jump to : navigation , search This article is about the Kygo and Selena Gomez song . For the Bob Dylan song , see It Ai
n't Me , Babe .
</item 9>

<item 10>
It Ain't Me
Mainstream Top 40 ( Billboard ) US Rhythmic ( Billboard ) 17 US Anglo ( Monitor Latino ) Venezuela English ( Record Report ) Year - end charts ( edit ) Chart (
2017 ) Position Australia ( ARIA ) 20 Austria ( Ö3 Austria Top 40 ) 10 Belgium ( Ultratop Flanders ) 13 Belgium ( Ultratop Wallonia ) Canada ( Canadian Hot 100
) 8 Denmark ( Tracklisten ) 10 Germany ( Official German Charts ) 13 Hungary ( Rádiós Top 40 ) 10 Hungary ( Single Top 40 ) 17 Hungary ( Stream Top 40 ) 6
Israel ( Media Forest ) 32 Italy ( FIMI ) 26 Netherlands ( Single Top 100 ) 6 New Zealand ( Recorded Music NZ ) 20 Poland ( ZPAV ) 36 Slovenia ( SloTop50 ) 19
Sweden ( Sverigetopplistan ) Switzerland ( Schweizer Hitparade ) 5 UK Singles ( Official Charts Company ) 25 US Billboard Hot 100 27 US Dance / Electronic Songs
( Billboard ) US Mainstream Top 40 ( Billboard ) 5 Certifications ( edit ) Region Certification Certified units / Sales Australia (
</item 10>

<item 11>
It Ain't Me
000 United States ( RIAA ) Platinum 1,000,000 sales figures based on certification alone shipments figures based on certification alone sales + streaming
figures based on certification alone Release history ( edit ) Region Date Version Format Label Ref . Italy 16 February 2017 Original Contemporary hit radio Sony
Various 17 February 2017 Single Digital download Sony Ultra United States 28 February 2017 Original Mainstream radio Ultra 7 March 2017 Rhythmic radio Sony
Ultra United Kingdom 17 March 2017 Contemporary hit radio United States 28 March 2017 Hot adult contemporary Various 7 April 2017 Tiësto 's AFTR : HRS Remix
Digital download References ( edit ) Jump up ^ https://www.pandora.com/artist/kygo-and-selena-gomez/it-aint-me-single/it-aint-me/TR9c9kdKhgc9Xcm ^ Jump up to :
Bein , Kat ( 23 February 2017 ) . `` Selena Gomez Is ' an Old Soul With a Beautiful Baby Face , ' Says ' It Ai n't Me ' Songwriter '' . Billboard . Retrieved 24
February 2016 .
</item 11>

<item 12>
It Ain't Me
Chart performance ( edit ) In the US , `` It Ai n't Me '' debuted at number 93 on the Billboard Hot 100 , selling 19,000 copies and accumulating 1.7 million
streams in its first day . Following its first full week of tracking , the song climbed to number 12 , aided by sales of 67,000 copies , 15.5 million streams
and a 19 million airplay audience . `` It Ai n't Me '' became Kygo 's highest - charting single in the US , surpassing the number 92 peak of his 2014 single ``
Firestone '' , and marked Gomez 's seventh top 10 entry in less than four years , continuing her `` chart hot streak '' according to Gary Trust of Billboard
magazine . As of May 2017 , the song has sold 484,000 copies in the United States . It peaked at number 10 making it Kygo 's first top 10 and Gomez 's seventh
top 10 overall .
</item 12>

<item 13>
It Ain't Me
It was released by Interscope Records , Sony and Ultra on 17 February 2017 as the lead single from Kygo 's first EP , Stargazing . The song was written by Kygo
, Gomez , Andrew Watt , Brian Lee and Ali Tamposi . It was produced by Kygo , Watt , Ben Rice and Louis Bell . A dance - pop , electropop and tropical house
song , `` It Ai n't Me '' comprises an acoustic guitar line , and a build - drop arrangement in its chorus featuring pulsing piano notes , bass , synthesizers ,
finger - snap claps and pan flute melodies . Gomez sings the track in a husky tone , while in the chorus her vocals are reduced to recurring syllables . The
lyrics are nostalgic and narrate a past relationship ruined by alcoholism and partying too often . In addition to reaching number one in Croatia , Lebanon , and
Norway , the song attained a top five peak in Australia , Austria , Belgium , Canada , the Czech Republic , Denmark , Finland , France , Germany , Greece ,
Hungary , Ireland , the Netherlands , New Zealand , Poland , Portugal , Slovakia , Sweden and Switzerland .
</item 13>

<item 14>
It Ain't Me
Gomez first teased the single with two Instagram stories on 3 February 2017 . The first teaser showed a half - profile of the singer with a black `` X '' over
her mouth as a 10 - second snippet plays with the lyrics , `` I had a dream / we were back to 17 / summer nights and liberties / never growing up , '' while the
second teaser was a snippet of the song 's beat . Gomez later revealed the single 's cover art and release date on Instagram on 13 February 2017 , and shared
three teasers of the song on Snapchat the following day . `` It Ai n't Me '' was released for digital download by Interscope , Sony and Ultra Music on 17
February 2017 as the first single from Kygo 's upcoming second studio album . Interscope was the primary label since it is Gomez 's label . A remix of the song
featuring actor Vin Diesel was released on Facebook on 18 February 2017 . `` It Ai n't Me '' was sent to contemporary hit radio in the US on 28 February 2017 .
</item 14>

<item 15>
It Ain't Me
Kygo and Shear suggested that they continue working on the song . After Kygo and Shear had left , Tamposi told Watt and Lee to play guitar and `` Fleetwood Mac
it '' , spawning a 45 - minute jam session as well as the demo of `` It Ai n't Me '' , a simple acoustic guitar recording with Tamposi on vocals . Watt , Lee
and Tamposi then asked Kygo to return to their studio to hear `` It Ai n't Me '' for a second time . Tamposi recalled , `` When they pushed the space bar to
play the song , ( Kygo ) went from this very sweet , polite , charming young man to this super-human producer guy . I was watching his eyes go back , left and
right , just mapping out how he envisioned the production of the song . He was extremely excited '' . Lee and Tamposi then left for Kygo and Watt to work on the
production where they followed the melodies and message of the demo . According to Tamposi , the producers brought the song to life .
</item 15>

<item 16>
It Ain't Me
Critical reception ( edit ) `` It Ai n't Me '' received positive reviews from music critics . Matt Medved of Billboard magazine regarded it as one of Gomez 's
most mature - sounding releases and appreciated Kygo 's usage of her vocals , adding that the song showed both collaborators ' `` best sides '' . Similarly ,
Alexia Hernandez of Entertainment Weekly deemed it `` perhaps her most mature tune to date '' . In The New York Times , Jon Pareles described the track as a ``
righteous kiss - off '' , complimenting the subtle and varied production . Pedro Pincay of Vibe magazine said Kygo and Gomez `` cooked up something special '' .
Kat Bein of Billboard magazine placed `` It Ai n't Me '' at number one in her list of ten best Kygo songs , writing that Gomez 's `` powerful and strong ''
vocals took `` Kygo 's collaborative vocal game to a whole new level '' and the chorus arrangement brought `` a certain edginess new to Kygo 's catalogue '' ,
concluding that the song showed growth and `` maybe heralds a new era of Kygo 's sound '' .
</item 16>

<item 17>
It Ain't Me
Enter It Ai n't Me in the search field and then press Enter . Jump up ^ `` American single certifications -- Kygo & Selena Gomez -- It Ai n't Me '' . Recording
Industry Association of America . Retrieved 7 June 2017 . If necessary , click Advanced , then click Format , then select Single , then click SEARCH Jump up ^
`` Kygo & Selena Gomez - It Ai n't Me RadioDate '' . Radioairplay.fm. 16 February 2017 . Retrieved 9 September 2017 . Jump up ^ ( 1 ) Jump up ^ `` BBC - Radio 1
- Playlist '' . BBC Radio 1 . 17 March 2017 . Archived from the original on 18 March 2017 . Retrieved 21 June 2017 . Jump up ^ `` Music Meeting for March 28 ''
. Play IGA . Archived from the original on 28 March 2017 . External links ( edit ) Lyrics of this song at MetroLyrics Kygo Discography Studio albums Cloud Nine
( 2016 ) Kids in Love ( 2017 ) EPs Stargazing ( 2017
</item 17>

<item 18>
It Ain't Me
`` It Ai n't Me '' debuted at number nine on the UK Singles Chart with first - week sales of 31,380 units , giving Kygo his second top 10 single ( after ``
Firestone '' ) in the UK and Gomez her third ( after `` Naturally '' and `` Come & Get It '' ) . It rose to number seven in its second week , selling 33,466
units . In Australia , `` It Ai n't Me '' debuted at number nine on the ARIA Singles Chart becoming both Kygo and Gomez 's first top 10 debut and highest -
charting single in the country , as well as Kygo 's second top 10 entry after `` Firestone '' and Gomez 's third following `` Good for You '' and `` We Do n't
Talk Anymore '' . Music Video ( edit ) A music video , directed by Philip R. Lopez , was released on 24 April 2017 on Kygo 's official Vevo channel . The video
revolves around a couple involved in a motorcycle accident . The boyfriend is rendered comatose . The video depicts the boyfriend 's unconscious state , with
the girlfriend dancing and singing by his bedside at the hospital .
</item 18>

<item 19>
It Ain't Me
According to Tamposi , the producers brought the song to life . The three songwriters would usually spend several months pitching their songs to different
singers , but with `` It Ai n't Me '' Gomez heard it about a month afterward and recorded it a few days later . Tamposi was called back for the vocal sessions
with Gomez where they shared a similar emotional vision for `` It Ai n't Me '' , basing it on their own personal experiences . Recalling the sessions , Tamposi
said she was impressed with Gomez 's involvement and the ideas she came up with for the song . Music and lyrics ( edit ) A dance - pop , electropop and tropical
house song , `` It Ai n't Me '' is composed in the key of C Major and is set in the time signature of alla breve at a tempo of 100 beats per minute . Gomez 's
vocal range spawns from the low note G to the high note E , while the music follows the chord progression of Am -- C -- F -- C -- F -- C -- G. While the piano
later in the song plays in a Chord Progression of : Am -- C -- G -- F -- Am -- C -- G .
</item 19>

<item 20>
It Ain't Me
40 ( Billboard ) 5 Certifications ( edit ) Region Certification Certified units / Sales Australia ( ARIA ) 4 × Platinum 280,000 Austria ( IFPI Austria )
Platinum 30,000 Belgium ( BEA ) 2 × Platinum 60,000 Canada ( Music Canada ) 6 × Platinum 480,000 Denmark ( IFPI Denmark ) Platinum 60,000 France ( SNEP )
Diamond 250,000 Ireland ( IRMA ) 5 × Platinum 75,000 Italy ( FIMI ) 3 × Platinum 150,000 Mexico ( AMPROFON ) 5 × Platinum 300,000 New Zealand ( RMNZ ) Platinum
30,000 Poland ( ZPAV ) 2 × Platinum 40,000 Portugal ( AFP ) 5 × Platinum 100,000 Spain ( PROMUSICAE ) 2 × Platinum 80,000 Sweden ( GLF ) 7 × Platinum 280,000
Switzerland ( IFPI Switzerland ) Platinum 30,000 United Kingdom ( BPI ) Platinum 600,000 United States ( RIAA ) Platinum 1,000,
</item 20>
=== END ITEM id=950af4a975a3a3db ===

=== ITEM id=10de09a74f43f2b3 ===
Gold sentences and facts:
Sentence 0:  It is known for producing the long-running series "Tom Goes to the Mayor", "Nathan For You", "Tim and Eric Awesome Show, Great Job!
  Fact 0.0: The entity referred to as 'It' is known for producing the long-running series 'Tom Goes to the Mayor'.
  Fact 0.1: The entity referred to as 'It' is known for producing the long-running series 'Nathan For You'.
  Fact 0.2: The entity referred to as 'It' is known for producing the long-running series 'Tim and Eric Awesome Show, Great Job!'.
Sentence 1: " and "Check It Out!
  Fact 1.0: 'Check It Out!' is a series title.
Sentence 2:  with Dr. Steve Brule".
  Fact 2.0: The series title is 'Check It Out! with Dr. Steve Brule'.
Sentence 3: Check It Out!
  Fact 3.0: Check It Out! is a title.
Sentence 4:  with Dr. Steve Brule is an American sketch comedy television series that is a spin-off of "Tim and Eric Awesome Show, Great Job!
  Fact 4.0: Check It Out! with Dr. Steve Brule is an American sketch comedy television series.
  Fact 4.1: Check It Out! with Dr. Steve Brule is a spin-off of 'Tim and Eric Awesome Show, Great Job!'.

Retrieved items:
<item 1>
Check It Out! with Dr. Steve Brule
Check It Out!

 with Dr. Steve Brule is an American sketch comedy television series that is a spin-off of "Tim and Eric Awesome Show, Great Job!

" starring John C. Reilly as Dr. Steve Brule.

 The series premiered on Cartoon Network's late night programming block, Adult Swim, on May 16, 2010.

 The program follows Brule as he examines different facets of living.

 His severe naivete and social awkwardness generally land him in embarrassing situations, though he largely remains ignorant of any embarrassment he's causing
himself.

 As the series progresses, he reveals shocking and sometimes horrifying details about his past and personal life.
</item 1>

<item 2>
Small Apartments
Small Apartments is a 2012 American comedy film directed by Jonas Åkerlund.

 It tells the story of Franklin Franklin, played by Matt Lucas, who by mistake kills his landlord, Mr. Olivetti, played by Peter Stormare.

 The cast co-stars Dolph Lundgren, Johnny Knoxville, James Caan, Billy Crystal, Juno Temple, Rebel Wilson, Saffron Burrows and Amanda Plummer.

 The screenplay was written by Chris Millis and adapted from his own novella.

 The film premiered at the South by Southwest Film Festival on March 10, 2012.
</item 2>

<item 3>
Friends of the People
Friends of the People is an American sketch comedy television series.

 It was slated to premiere on TruTV in summer 2014, but was pushed to October 28, 2014, as part of the network's shift in their programming direction.

 Many of the cast members (Jennifer Bartels, Jermaine Fowler, and Lil Rel Howery) were originally reported to be cast members of a planned revival of In Living
Color which never materialized.

 The show's first season consists of 10 episodes.

 This makes it the network's first sketch comedy show.

 The series holds a TV-14 rating, though select episodes are rated TV-MA--also a first for the truTV network.
</item 3>

<item 4>
Abso Lutely Productions
Abso Lutely Productions is a film and television production company owned by actor and producers Tim Heidecker, Eric Wareheim and producer Dave Kneebone.

 It is known for producing the long-running series "Tom Goes to the Mayor", "Nathan For You", "Tim and Eric Awesome Show, Great Job!

" and "Check It Out!

 with Dr. Steve Brule".
</item 4>

<item 5>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 5>

<item 6>
Dave Kneebone
Dave Kneebone is an American producer.

 Along with Eric Wareheim and Tim Heidecker he runs Abso Lutely Productions which produces a variety of television and films.

 His role has been described as the business chief and "straight man" at Abso Lutely.

 Kneebone has worked as a producer on a variety of television shows including "Comedy Bang!

 Bang!

", "Nathan for You", and "Tim and Eric Awesome Show, Great Job!

".

 He is also listed a producer on the feature film "Tim and Eric's Billion Dollar Movie".
</item 6>

<item 7>
In Living Color
In Living Color is an American sketch comedy television series that originally ran on Fox from April 15, 1990, to May 19, 1994.

 Brothers Keenen and Damon Wayans created, wrote and starred in the program.

 The show was produced by Ivory Way Productions in association with 20th Century Fox Television and was taped at stage 7 at the Fox Television Center on Sunset
Boulevard in Hollywood, California.

 The title of the series was inspired by the NBC announcement of broadcasts being presented "in living color" during the 1960s, prior to mainstream color
television.

 It also refers to the fact that most of the show's cast were black, unlike other sketch comedy shows such as "Saturday Night Live" whose casts are mostly
white.

 It was controversial due to the Wayans' decision to portray African-American humor from the ghetto in a time when mainstream American tastes regarding black
comedy had been set by more upscale shows such as "The Cosby Show", causing an eventual feud for control between Fox executives and the Wayans.
</item 7>

<item 8>
David Jablin
David Jablin is an award winning comedy producer and director and one of the pioneers of original television programming for Pay Television.

 In 1981 he created and produced the innovative comedy anthology series "Likely Stories" for HBO/Cinemax, which featured the directing debuts of Rob Reiner,
Danny DeVito, Christopher Guest, and Billy Crystal.
</item 8>

<item 9>
Empty Orchestra
"Empty Orchestra" is the fourth episode of the third series of the British dark comedy anthology television programme "Inside No. 9".

 Written by Steve Pemberton and Reece Shearsmith and directed by Guillem Morales, the episode first aired on 7 March 2017, on BBC 2.

 The episode is set in a karaoke booth, and follows a group of work colleagues—Greg (Shearsmith), Fran (Sarah Hadland), Connie (Tamzin Outhwaite), Janet (Emily
Howlett) and Duane (Javone Prince)—celebrating the promotion of Roger (Pemberton).

 Rebekah Hinds also stars.
</item 9>

<item 10>
List of Jimmy Fallon games and sketches
The following is a list of recurring games, sketches, and other comedy routines from the NBC late night talk show "The Tonight Show Starring Jimmy Fallon", and
its predecessor, "Late Night with Jimmy Fallon".

 The sketches feature host Jimmy Fallon, house band The Roots, announcer/sidekick Steve Higgins, the show's writers, celebrity guests, and audience members.

 Most of the skits below appeared only on "Late Night", while some have carried over to the "Tonight Show".
</item 10>

<item 11>
HGTV Design Star S3 (2008): Katrina-home finale; Jennifer Bertrand won a viewer vote and her own show. Friends of the People (2014): TruTV’s first sketch
series, with 10 episodes and former In Living Color revival cast members. In Living Color (1990–94): Wayans-created Fox series, notable for Black-centered humor
and disputes with executives. Key & Peele (2012–15): 53 episodes across five seasons, plus a Super
</item 11>

<item 12>
Richard Appel
Richard James Appel (born May 21, 1963) is an American writer, producer and former attorney.

 Since 2012, he has served as an Executive Producer and co-showrunner of "Family Guy" on Fox.

 Growing up in Wilmette, Illinois, Appel developed a love of comedy and dreamed of a career as a comedy writer; he attended Harvard University and wrote for the
"Harvard Lampoon".

 Following in his mother's footsteps, Appel instead became a lawyer.

 After attending law school he started out as a law clerk for Judge John M. Walker, Jr. before becoming a federal attorney, serving as assistant U.S. attorney
for the United States District Court for the Southern District of New York for three years.

 In 1994, he moved into comedy writing when he was hired for "The Simpsons", writing seven episodes of the show including "Mother Simpson".

 He moved on to become showrunner and executive producer of "King of the Hill" before creating the sitcom "A.U.S.A.".

 He then worked on "The Bernie Mac Show", "Family Guy" and "American Dad!

" before co-creating "The Cleveland Show".

 He was married to the writer Mona Simpson.
</item 12>

<item 13>
Upright Citizens Brigade (TV series)
Upright Citizens Brigade is an American sketch comedy television series that premiered on August 19, 1998 on Comedy Central.

 The show aired for three seasons with each season consisting of ten episodes.

 The series featured four members of Upright Citizens Brigade, an improvisational sketch comedy group.

 The cast included Matt Besser, Amy Poehler, Ian Roberts, and Matt Walsh.

 The cast would later reunite for another series of a similar format that premiered in 2016 on Seeso.
</item 13>

<item 14>
Studio 60’s 2006 pilot, written by Aaron Sorkin and directed by Thomas Schlamme, introduces a chaotic fictional sketch show. The Office’s “Two Weeks” (2009)
follows Michael’s planned paper-company startup and Pam’s copier struggle; its 2013 finale closes the series as episodes 200–201. Two and a Half Men ran from
2003 to 2015. Charlie Sheen’s final episode, “That Darn Priest,” preceded his
</item 14>

<item 15>
The Roy Files
The Roy Files is an Irish-based British children's television show, filmed in Dublin, Ireland, which was broadcast by CBBC in the United Kingdom and ABC Me in
Australia.

 It began airing 7 December 2015.

 The show centres on the title character Roy O'Brien, the 11-year-old animated son of a live-action family.

 The series is a spin-off from "ROY", an Irish-British television show which ran from 1 July 2009 to 7 April 2015.

 It stars Jason Cullen (replacing Scott Graham as Roy), Simon Delaney, Cathy Belton and Martha Byrne.
</item 15>

<item 16>
And There's More
And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
</item 16>

<item 17>
The collection profiles entertainers, creators, and fictional characters across film, television, music, comedy, and magic. Highlights include magician Criss
Angel’s Las Vegas shows; actors such as Michael Crawford, Matthew Perry, Josh Charles, and Glenn Quinn; comedians and creators behind *In Living Color*,
*Upright Citizens Brigade*, and *Family Guy*; and performers including Nat and Alex Wolff and MatPat. It also covers productions such as *American Pie Presents:
Band Camp* and *
</item 17>

<item 18>
List of Key &amp; Peele episodes
"Key & Peele" is an American sketch comedy television series starring Keegan-Michael Key and Jordan Peele, both former cast members of "MADtv".

 Each episode of the series consists of several pre-taped sketches starring the two actors.

 The sketches cover a variety of societal topics, often with a focus on African-American culture and race relations.

 The series premiered on January 31, 2012 and ended on September 9, 2015, with a total of 53 episodes, over the course of five seasons.

 A special entitled "Key & Peele's Super Bowl Special" aired on January 30, 2015.
</item 18>

<item 19>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 19>

<item 20>
Bagboy (TV special)
Bagboy is a 2015 American television special produced for Adult Swim, and aired on February 21, 2015, to positive critical reception.

 Written and directed by Tim Heidecker and Eric Wareheim for Abso Lutely Productions and John C. Reilly, the special is a fictional sitcom pilot in the universe
of "Tim and Eric Awesome Show, Great Job!

", written by and starring Reilly's recurring "Tim and Eric" character Dr. Steve Brule.

 This is the second "Tim and Eric" spin-off to feature the Dr. Steve Brule character after "Check it Out!

 with Dr. Steve Brule".
</item 20>
=== END ITEM id=10de09a74f43f2b3 ===

=== ITEM id=d76435ba850eb243 ===
Gold sentences and facts:
Sentence 0: Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.
  Fact 0.0: Sir Nicholas Robert Hytner was born on 7 May 1956.
  Fact 0.1: Sir Nicholas Robert Hytner is an English theatre director.
  Fact 0.2: Sir Nicholas Robert Hytner is an English film director.
  Fact 0.3: Sir Nicholas Robert Hytner is an English film producer.
Sentence 1: Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.
  Fact 1.0: Maya Deren was born on April 29, 1917.
  Fact 1.1: Maya Deren died on October 13, 1961.
  Fact 1.2: Maya Deren was born Eleanora Derenkowskaia.
  Fact 1.3: The birth name Eleanora Derenkowskaia is given in Russian as Элеоно́ра Деренко́вская.
  Fact 1.4: Maya Deren was a Russian-American filmmaker.
  Fact 1.5: Maya Deren was one of the most important American experimental filmmakers in the 1940s and 1950s.
  Fact 1.6: Maya Deren was one of the most important American entrepreneurial promoters of the avant-garde in the 1940s and 1950s.
Sentence 2:  Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
  Fact 2.0: Maya Deren was also a choreographer.
  Fact 2.1: Maya Deren was also a dancer.
  Fact 2.2: Maya Deren was also a film theorist.
  Fact 2.3: Maya Deren was also a poet.
  Fact 2.4: Maya Deren was also a lecturer.
  Fact 2.5: Maya Deren was also a writer.
  Fact 2.6: Maya Deren was also a photographer.

Retrieved items:
<item 1>
Nicholas Mele
Nicholas Mele is an actor who has starred in many movies and on television.

 His first movie role was in the 1976 movie "The Ritz".

 Other movie roles include "Some Kind of Hero" (1982) and "Young Doctors in Love" (1982).

 His most well-known film role was in the 1988 hit horror movie "" as Dennis Johnson.

 A year later, he reprised his role in the hit sequel "".

 His most recent movie is the 2003 film "The Great Gabble".
</item 1>

<item 2>
Maya Deren Award
The American Film Institute Award for Independent Film and Video Artists, subtitled and generally known as the Maya Deren Award, was an award presented to
filmmakers and video artists by the American Film Institute to honor independent filmmaking.

 Named for the avant-garde experimental film artist Maya Deren, it was given from 1986 through 1996.
</item 2>

<item 3>
Nina, the Flower Girl
Nina, the Flower Girl is a lost 1917 silent drama film produced by D. W. Griffith through his Fine Arts Films and distributed by Triangle Film Corporation.

 The film starred Bessie Love, an up-and-coming ingenue actress.

 It also marked the final acting role for Elmer Clifton, who was by then moving on to directing full-time.
</item 3>

<item 4>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 4>

<item 5>
The passage profiles actresses, voice performers, filmmakers, singers, and pageant figures. Highlights include Rachelle Henry’s acting and socially themed short
films; Rachelle Lefevre’s *Twilight* role; Eva Gabor’s *Green Acres* and Disney voice work; Andrea Robinson’s singing in *Sister Act*; and Kelly Metzger’s
animation roles. It also notes Amy O’Neill in *Honey, I Shrunk the Kids*, Heather Burns in *Miss Cong
</item 5>

<item 6>
Nicholas Hytner
Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.

 He was previously the Artistic Director of London's National Theatre.

 His major successes while director include "Miss Saigon", "The History Boys" and "One Man, Two Guvnors".
</item 6>

<item 7>
At Land
At Land (1944) is a 15-minute silent experimental film written, directed by, and starring Maya Deren.

 It has a dream-like narrative in which a woman, played by Deren, is washed up on a beach and goes on a strange journey encountering other people and other
versions of herself.

 Deren once said that the film is about the struggle to maintain one's personal identity.
</item 7>

<item 8>
Filmworks X: In the Mirror of Maya Deren
Filmworks X: In the Mirror of Maya Deren features a score for film by John Zorn.

 The album was released on Zorn's own label, Tzadik Records, in 2001 and contains music that Zorn wrote and recorded for the documentary film "In the Mirror of
Maya Deren" on the life and work of Maya Deren directed by Martina Kudlácek.
</item 8>

<item 9>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 9>

<item 10>
Fayard Nicholas
Fayard Antonio Nicholas (October 20, 1914 – January 24, 2006) was an American choreographer, dancer and actor.

 He and his younger brother Harold Nicholas made up the Nicholas Brothers tap-dance duo, who starred in the MGM musicals "An All-Colored Vaudeville Show"
(1935), "Stormy Weather" (1943), "The Pirate" (1948), and "Hard Four" (2007).

 The Nicholas brothers also starred in the 20th Century-Fox musicals "Down Argentine Way" (1940), "Sun Valley Serenade" (1941), and "Orchestra Wives" (1942).
</item 10>

<item 11>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 11>

<item 12>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 12>

<item 13>
In the Mirror of Maya Deren
The documentary In the Mirror of Maya Deren ("Im Spiegel der Maya Deren", 2002) is a film about avant garde filmmaker Maya Deren (1917-1961) by Austrian film
maker Martina Kudlacek.

 It is based on the biography "The Legend of Maya Deren".
</item 13>

<item 14>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 14>

<item 15>
The entries profile filmmakers Pamela B. Green, Ava DuVernay, Howard Barish, Dana Brown, Matthew O’Neill, and the Maya Deren Award; actors Emayatzy Corinealdi
and Issa Rae; musicians Emel Mathlouthi, Siti binti Saad, and Angélique Kidjo; fitness figures Ingrid Romero and Anais Zanotti; and YouTubers Lilly Singh, Wayne
Goss, and Wengie. They
</item 15>

<item 16>
Ian Schneider is an independent American director and screenwriter. Mary Sweeney, a longtime David Lynch collaborator, edited and produced *Twin Peaks*, *Lost
Highway*, *The Straight Story* and *Mulholland Drive*; she teaches at USC and chairs Film Independent. Angelo Badalamenti scored Lynch works and won a Grammy.
Brian Ralston, Nancy Schreiber and John Bailey are established composers/cinematographers; Bailey led the Motion Picture Academy. Jon Paul Puno is
</item 16>

<item 17>
Mary Sweeney
Mary Sweeney is an American film producer, director, writer and film editor, who collaborated for 20 years with her husband, avant-garde American film director,
David Lynch.

 Sweeney worked with Lynch on several films and television series, most notably the original "Twin Peaks" series (1990), "Lost Highway" (1997), "The Straight
Story", (1999) and "Mulholland Drive" (2001).

 Sweeney is the Dino and Martha De Laurentiis Endowed Professor in the Writing Division of the School of Cinematic Arts at the University of Southern
California.

 She is the Chair of the Film Independent Board of Directors.
</item 17>

<item 18>
Maya Deren
Maya Deren (April 29, 1917 – October 13, 1961), born Eleanora Derenkowskaia (Russian: Элеоно́ра Деренко́вская ), was a Russian-American filmmaker and one of the
most important American experimental filmmakers and entrepreneurial promoters of the avant-garde in the 1940s and 1950s.

 Deren was also a choreographer, dancer, film theorist, poet, lecturer, writer and photographer.
</item 18>

<item 19>
Nitish Roy
Nitish Roy is an Indian film art director, production designer, and costume designer in Hindi cinema and a Bengali Film Director, who is also known for his work
with art cinema directors, Shyam Benegal, Mrinal Sen and Govind Nihlani, Hindi mainstream cinema, directors like Rajkumar Santoshi, as well as international
directors like Mira Nair and Gurinder Chadha.
</item 19>

<item 20>
Julia (1977 film)
Julia is a 1977 American drama film directed by Fred Zinnemann, from a screenplay by Alvin Sargent.

 It is based on a chapter from Lillian Hellman's book "Pentimento" about the author's relationship with a lifelong friend, "Julia," who fought against the Nazis
in the years prior to World War II.

 Hellman said the story was true, but critics have challenged its accuracy.

 The film in DeLuxe Color was produced by Richard Roth, with Julien Derode as executive producer and Tom Pevsner as associate producer.
</item 20>
=== END ITEM id=d76435ba850eb243 ===
