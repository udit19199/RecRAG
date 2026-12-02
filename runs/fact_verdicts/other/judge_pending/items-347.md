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

This file has 3 items.

=== ITEM id=aba4b319fcf4edaf ===
Gold sentences and facts:
Sentence 0: `` Where Have All the Flowers Gone ? '' is a modern folk - style song . The melody and the first three verses were written by Pete Seeger in 1955 and published in Sing Out ! magazine . Additional verses were added in May 1960 by Joe Hickerson , who turned it into a circular song . Its rhetorical `` where ? '' and meditation on death place the song in the ubi sunt tradition . In 2010 , the New Statesman listed it as one of the `` Top 20 Political Songs '' .
  Fact 0.0: Where Have All the Flowers Gone? is a modern folk-style song.
  Fact 0.1: The melody of Where Have All the Flowers Gone? was written by Pete Seeger in 1955.
  Fact 0.2: The first three verses of Where Have All the Flowers Gone? were written by Pete Seeger in 1955.
  Fact 0.3: The melody of Where Have All the Flowers Gone? was published in Sing Out! magazine.
  Fact 0.4: The first three verses of Where Have All the Flowers Gone? were published in Sing Out! magazine.
  Fact 0.5: Additional verses of Where Have All the Flowers Gone? were added in May 1960 by Joe Hickerson.
  Fact 0.6: Joe Hickerson turned Where Have All the Flowers Gone? into a circular song.
  Fact 0.7: The rhetorical 'where?' and meditation on death of Where Have All the Flowers Gone? place the song in the ubi sunt tradition.
  Fact 0.8: In 2010, the New Statesman listed Where Have All the Flowers Gone? as one of the 'Top 20 Political Songs'.

Retrieved items:
<item 1>
Where Have All the Flowers Gone?
Version Title Artist Basque Loreak non dira ? Lou Topet , Harkaitz Cano Belarusian Дзе кветкі ўсе ? Bar Akaryna Bengali কোথায় গেল তারা ? ( Kothay Gelo Tara )
Kabir Suman Catalan Què se n'ha fet d'aquelles flors ? Roslyn Smith , La Marta ( Club Super3 ) Chinese 花 兒 怎麼 不見 了 ? Poon Sow Keng ( 潘秀瓊 ) Croatian Kamo je
cvijeće otišlo ? Monia Verardi Czech Řekni , kde ty kytky jsou Judita Čeřovská , Marie Rottrová , Marta Kubišová Danish Where Have All the Flowers Gone Savage
Rose Dutch Zeg me waar de bloemen zijn Jaap Fischer English Where have all the flowers gone ?
</item 1>

<item 2>
Where Have All the Flowers Gone?
Sing Out ! . 53 ( 2 ) : 76 . ^ Jump up to : Joe Hickerson . `` Where Have All the Flowers Gone ? '' . presentation to SEM ( Society for Ethnomusicology ) , 50th
Annual Meeting in Atlanta ( quoted in thread ) . Mudcat.org . Retrieved October 20 , 2009 . ^ Jump up to : Smith , Ian K ( March 25 , 2010 ) . `` Top 20
Political Songs : Where Have All the Flowers Gone '' . New Statesman . Retrieved March 25 , 2010 . Jump up ^ A Folk Legend 's Fertile Ground , Oberlin Alumni
Magazine , summer 2014 Jump up ^ Notes from : Where Have All the Flowers Gone - The Songs of Pete Seeger ^ Jump up to : Dunaway , David King ( 2008 ) . How Can
I Keep From Singing ? The Ballad of Pete Seeger , pp. 228 - 30 . Random House , Inc . ISBN 0 - 345 - 50608 - 1 .
</item 2>

<item 3>
Where Have All the Flowers Gone?
Where Have All the Flowers Gone ? - Wikipedia Where Have All the Flowers Gone ? Jump to : navigation , search For the 2008 documentary , see Where Have All the
Flowers Gone ? ( film ) . 1960 release on The Rainbow Quest LP , Folkways , FA 2454 , by Pete Seeger Columbia Hall of Fame 45 rpm single release as 13 - 33088
featuring the November 1962 version . August 1965 . `` Where Have All The Flowers Gone ? '' Song Language English Composer ( s ) Pete Seeger Lyricist ( s ) Pete
Seeger and Joe Hickerson `` Where Have All the Flowers Gone ? '' is a modern folk - style song . The melody and the first three verses were written by Pete
Seeger in 1955 and published in Sing Out ! magazine . Additional verses were added in May 1960 by Joe Hickerson , who turned it into a circular song . Its
rhetorical `` where ? '' and meditation on death place the song in the ubi sunt tradition . In 2010 , the New Statesman listed it as one of the `` Top 20
Political Songs '' .
</item 3>

<item 4>
Where Have All the Flowers Gone?
Versions ( edit ) The Kingston Trio recorded the song in 1961 . Believing it to be a traditional song , they claimed authorship , although upon notice from
Seeger they had their name removed and credited Seeger and Hickerson . Seeger acknowledged their success with this song . Their single , with `` O Ken Karanga
'' as the A-side and the hit `` Where Have All The Flowers Gone ? '' the B - side , reached # 21 in the 1962 Billboard Hot 100 chart and # 4 on the Easy
Listening chart . Peter , Paul and Mary included the song on their eponymous debut album ( which spent five weeks as the # 1 album in the country ) in 1962 .
Marlene Dietrich performed the song in English , French , and German . The song was first performed in French ( as `` Qui peut dire où vont les fleurs ? '' ) by
Marlene in 1962 at a UNICEF concert . She also recorded the song in English and in German , the latter titled `` Sag ' mir , wo die Blumen sind '' , with lyrics
translated by Max Colpet .
</item 4>

<item 5>
Pete Seeger created “Where Have All the Flowers Gone?” and recorded a three-verse version for *The Rainbow Quest* (July 1960); Joe Hickerson added two verses
and a reprise in May 1960. Published in *Sing Out!* in 1962, Seeger’s recordings appeared on *The Bitter and the Sweet* and *Pete Seeger’s Greatest Hits*; a
1965 single paired it with “Little Boxes.” The Kingston Trio recorded
</item 5>

<item 6>
“Where Have All the Flowers Gone?” was recorded by Roy Orbison, Eddy Arnold and the Needmore Creek Singers (1963; released on *Folk Song Book* in 1964), Vera
Lynn, The Brothers Four, and The Four Seasons (all 1964). Lars Lönndahl recorded the Swedish version “Inga blommor finns det mer,” translated by Beppe Wolgers;
Joan Baez recorded the German version “Sagt Mir wo die
</item 6>

<item 7>
“Where Have All the Flowers Gone?” has been recorded in many styles and languages. Versions include Chris de Burgh’s 2008 recording, sung at Harry Patch’s 2009
funeral; instrumental recordings by the Folkswingers and Sharon Isbin; and versions by Jimmy Somerville, The Tansads, Einstürzende Neubauten, and Lara Veronin.
Polish, Czech, Hungarian, and Croatian adaptations were also made, while Kirsten Hasberg created a parody
</item 7>

<item 8>
“Where Have All the Flowers Gone?” inspired numerous recordings: Johnny Rivers’ 1965 folk-rock hit reached No. 26 in the US and No. 9 in Canada. Grady Martin,
Harry Belafonte, Lester Flatt and Earl Scruggs, Walter Jackson, Wes Montgomery, the Landsmen, and Bill Anderson also recorded it. Rufus Harley made a
bagpipe-jazz version in 1969, released posthumously in 2006.
</item 8>

<item 9>
“Where Have All the Flowers Gone?” has been recorded by many artists: Bill Anderson (1971), Earth, Wind & Fire and Richie Havens (1972), Yellow Magic Orchestra
(1980; later included on *YMO GO HOME!*), Hannes Wader (German version, 1982), City (German version, 1983), Bernie Sanders (1987), and Olivia Newton-John
(2004). Oleg Nesterov created a Russian version in 1998
</item 9>

<item 10>
The material chiefly covers “Where Have All the Flowers Gone?,” Pete Seeger’s 1955 anti-war folk song, later completed as a circular song with Joe Hickerson’s
verses. It traces its folk-song origins, recordings, chart successes, and international adaptations, including versions by Marlene Dietrich, the Kingston Trio,
Johnny Rivers, and many others. It also summarizes “In the Pines,” Arthur Alexander’s “Where Have You Been (All My Life),” and other songs and
</item 10>

<item 11>
Where Have All the Flowers Gone?
Oğuz Tarihmen Ukrainian Де всі квіти , розкажи De vsi kvity , rozkazhy Maria Burmaka Ukrainian Квіти де ? Kvity De ? Yana Zavarzina Grammy Hall of Fame ( edit )
Pete Seeger 's recording of his composition was inducted into the Grammy Hall of Fame , which is a special Grammy award established in 1973 to honor recordings
that are at least 25 years old and that have `` qualitative or historical significance . '' Pete Seeger : Grammy Hall of Fame Awards Year recorded Title Genre
Label Year inducted 1964 `` Where Have All the Flowers Gone ? '' Folk ( single ) Columbia 2002 See also ( edit ) List of anti-war songs References ( edit ) Jump
up ^ Seeger , Pete . `` Where Have All the Flowers Gone '' . Sing Out ! . 11 ( 5 ) . Jump up ^ Hickerson , Joe ( 2009 -- 2010 ) . `` The Songfinder '' . Sing
Out ! . 53 ( 2 ) : 76 .
</item 11>

<item 12>
Where Have All the Flowers Gone?
The 1964 release of the song as a Columbia Records 45 single , 13 - 33088 , by Pete Seeger was inducted into the Grammy Hall of Fame in 2002 in the Folk
category . Contents ( hide ) 1 Composition 2 Versions 3 Grammy Hall of Fame 4 See also 5 References 6 Bibliography Composition ( edit ) Seeger found inspiration
for the song in October 1955 while he was on a plane bound for a concert at Oberlin College , one of the few venues which would hire him during the McCarthy era
. Leafing through his notebook he saw the passage , `` Where are the flowers , the girls have plucked them . Where are the girls , they 've all taken husbands .
Where are the men , they 're all in the army . '' These lines were taken from the traditional Cossack folk song `` Koloda - Duda '' , referenced in the Mikhail
Sholokhov novel And Quiet Flows the Don ( 1934 ) , which Seeger had read `` at least a year or two before '' . Seeger created a song which was subsequently
published in Sing Out in 1962 .
</item 12>

<item 13>
“Where Have All the Flowers Gone?” is an anti-war folk song written by Pete Seeger and first recorded in 1955. The material lists recordings and related works
by Seeger and The Weavers, plus versions by Marlene Dietrich, Johnny Rivers, The Searchers, and The Kingston Trio. It also includes Seeger’s family and
activism, Dietrich’s albums and singles, and links to related discographies and articles.
</item 13>

<item 14>
Pete Seeger wrote “Where Have All the Flowers Gone?” after finding a verse in his notebook while traveling to a 1955 concert at Oberlin College. The verse came
from the traditional Cossack song “Koloda-Duda,” encountered in Mikhail Sholokhov’s *And Quiet Flows the Don*. Seeger developed the song and published it in
*Sing Out!* in 1962. His 1964 Columbia single was inducted into the Grammy Hall of Fame
</item 14>

<item 15>
“Where Have All the Flowers Gone?” is a modern folk song whose melody and first three verses Pete Seeger wrote in 1955 and published in *Sing Out!* Joe
Hickerson added verses in May 1960, making it a circular song. Its repeated questions and meditation on death connect it to the *ubi sunt* tradition. A 1960
recording appeared on Seeger’s *The Rainbow Quest*; the song was named one of the New Statesman’s top 20 political songs
</item 15>

<item 16>
The Kingston Trio recorded “Where Have All the Flowers Gone?” in 1961, initially claiming authorship as a traditional song; after Pete Seeger’s intervention,
they credited Seeger and Joe Hickerson. Their 1962 release reached No. 21 on Billboard’s Hot 100 and No. 4 on Easy Listening. Peter, Paul and Mary included it
on their 1962 debut album. Marlene Dietrich performed and recorded French, English, and German versions; her German performance
</item 16>

<item 17>
The references document versions and related material for “Where Have All the Flowers Gone?” They include Marlene Dietrich’s recording “Sag mir, wo die Blumen
sind,” a Swedish album track, a blog post about “Inga blommor finns det mer,” Grady Martin’s *Instrumentally Yours*, the Grammy Hall of Fame database, and Pete
Seeger and Peter Blood’s 1993 book of stories, songs, and memories.
</item 17>

<item 18>
Where Have All the Flowers Gone?
Seeger created a song which was subsequently published in Sing Out in 1962 . He recorded a version with three verses on The Rainbow Quest album ( Folkways LP FA
2454 ) released in July 1960 . Later , Joe Hickerson added two more verses with a recapitulation of the first in May 1960 in Bloomington , Indiana . In 2010 ,
the New Statesman listed it as one of the `` Top 20 Political Songs '' . The song appeared on the compilation album Pete Seeger 's Greatest Hits ( 1967 )
released by Columbia Records as CS 9416 . Pete Seeger 's recording from the Columbia album The Bitter and the Sweet ( November 1962 ) , CL 1916 , produced by
John H. Hammond was also released as a Columbia Hall of Fame 45 single as 13 - 33088 backed by `` Little Boxes '' in August , 1965 . Versions ( edit ) The
Kingston Trio recorded the song in 1961 .
</item 18>

<item 19>
Where Have All the Flowers Gone?
Chris de Burgh has recorded a new version which is featured on his 2008 album Footsteps . The song was sung at the funeral of Harry Patch , the last British
soldier of the First World War , in Wells Cathedral on August 9 , 2009 . The Folkswingers recorded an instrumental version of the song for their second album 12
String Guitar ! Vol. 2 . A Polish - language version was sung by Sława Przybylska ( Polish title : `` Gdzie są kwiaty z tamtych lat ? '' ) A Czech - language
version of the song ( `` Řekni , kde ty kytky jsou '' ) was also created and recorded by several popular artists , such as Judita Čeřovská ( cz ) , Marie
Rottrová ( cz ) , or Marta Kubišová . Čeřovská 's version was one of the OST songs of Czech film Rebelové .
</item 19>

<item 20>
Where Have All the Flowers Gone?
ISBN 0 - 345 - 50608 - 1 . Jump up ^ Pete Seeger - Little Boxes / Where Have All the Flowers Gone . Discogs.com . Jump up ^ Pete Seeger - The Bitter and the
Sweet . Discogs.com . Jump up ^ Where Have All the Flowers Gone ? Second Hand Songs . Jump up ^ The Kingston Trio time line . The single was released on
December 18 , 1961 by the group on Capitol Records as a 45 single , 4671 . Source : Liner notes for The Kingston Trio : The Capital Years ( Capitol Records
CD7243 8 28498 2 7 ) . Jump up ^ Gilliland , John ( 1969 ) . `` Show 18 - Blowin ' in the Wind : Pop discovers folk music . ( Part 1 ) '' ( audio ) . Pop
Chronicles . University of North Texas Libraries . Track 5 . Jump up ^ Whitburn , Joel ( 2002 ) . Top Adult Contemporary : 1961 - 2001 . Record Research . p.
137 .
</item 20>
=== END ITEM id=aba4b319fcf4edaf ===

=== ITEM id=fce8d63731028db4 ===
Gold sentences and facts:
Sentence 0: Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C. , bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming the longest serving moderator in the program 's history .
  Fact 0.0: Network officials were concerned for the show's future.
  Fact 0.1: Network officials turned to Tim Russert.
  Fact 0.2: Tim Russert was the network's Washington, D.C., bureau chief.
  Fact 0.3: Tim Russert took over as moderator of Meet the Press on December 8, 1991.
  Fact 0.4: Tim Russert remained with Meet the Press until his death on June 13, 2008.
  Fact 0.5: Tim Russert became the longest serving moderator in the history of Meet the Press.
Sentence 1: Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966 -- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley 1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present
  Fact 1.0: Martha Rountree was moderator from 1947 to 1953.
  Fact 1.1: Ned Brooks was moderator from 1953 to 1965.
  Fact 1.2: Lawrence E. Spivak was moderator from 1966 to 1975.
  Fact 1.3: Bill Monroe was moderator from 1975 to 1984.
  Fact 1.4: Roger Mudd and Marvin Kalb were co-moderators from 1984 to 1985.
  Fact 1.5: Marvin Kalb was moderator from 1985 to 1987.
  Fact 1.6: Chris Wallace was moderator from 1987 to 1988.
  Fact 1.7: Garrick Utley was moderator from 1989 to 1991.
  Fact 1.8: Tim Russert was moderator from 1991 to 2008.
  Fact 1.9: Tom Brokaw was moderator in 2008.
  Fact 1.10: David Gregory was moderator from 2008 to 2014.
  Fact 1.11: Chuck Todd has been moderator since 2014.

Retrieved items:
<item 1>
Meet the Press
studios ) 3.2 Notable guests and events 4 Distribution 5 See also 6 References and footnotes 7 External links Format ( edit ) The program 's format consists of
an extended one - on - one interview with the host , and is sometimes followed by a roundtable discussion or one - on - two interview with figures in
adversarial positions , either Congressional members from opposite sides of the aisle or political commentators . Originally a half - hour program for most of
its history , the show expanded to 60 minutes starting with the September 20 , 1992 , broadcast . The program also features in - depth examinations of facts
behind political and general news stories ( particularly as part of a segment called the `` Data Download '' , introduced after Chuck Todd assumed duties as
moderator , which is conducted on a touchscreen within the main set . History ( edit ) Meet the Press set , November 1975 . On this broadcast , a sitting
American president ( Gerald Ford ) was , for the first time , a guest on a live television network news program .
</item 1>

<item 2>
Meet the Press
Meet the Press - Wikipedia Meet the Press Jump to : navigation , search This article is about the American public affairs program . For the Australian program ,
see Meet the Press ( Australian TV program ) . Meet the Press Genre Public affairs / news analysis program Created by Martha Rountree Lawrence E. Spivak
Directed by Rob Melick Presented by Chuck Todd ( for past moderators , see section ) Narrated by Fred Facey Bert Pence Dennis Haysbert Theme music composer John
Williams Opening theme `` The Pulse of Events '' ( fourth part of The Mission ) Country of origin United States Original language ( s ) English No. of seasons
70 No. of episodes 3,600 + ( weekly ) ( as of 2017 ) Production Executive producer ( s ) John Reiss Location ( s ) NBC News Washington Bureau , Washington ,
D.C.
</item 2>

<item 3>
Meet the Press
Jump up ^ `` Tim Russert hits ratings milestone '' . USA Today . April 24 , 2006 . Jump up ^ Jill Lawrence ( June 14 , 2008 ) . `` NBC 's Tim Russert dead at 58
'' . USA Today . Retrieved December 14 , 2008 . Jump up ^ `` NBC remembers Russert on first ' Meet the Press ' since his death '' . CNN.com/US . June 15 , 2008
. Retrieved December 14 , 2014 . Jump up ^ `` Transcript for August 15 -- Meet the Press '' . msnbc.com . August 15 , 2004 . Jump up ^ `` June 22 : Sen. Joe
Biden ( D - DE ) , Sen. Lindsey Graham ( R - SC ) , political roundtable '' . MSNBC.com . June 22 , 2008 . Jump up ^ `` NBC 's Tom Brokaw to moderate ' Meet the
Press ' through election '' . MSNBC.com . Retrieved June 22 , 2008 .
</item 3>

<item 4>
Meet the Press
First guest : James A. Farley , the former Postmaster General of the United States and former Democratic National Committee Chair . Whittaker Chambers states
Alger Hiss was a communist on August 27 , 1948 , radio broadcast , which leads to libel suit from Hiss , the Pumpkin Papers , and Justice 's indictment of Hiss
by December 1948 . First female guest : Elizabeth Bentley , a courier for a Communist spy ring , on September 12 , 1948 . An interview with Fidel Castro aired
April 19 , 1959 . Every U.S. President since John F. Kennedy has appeared on Meet the Press , although not necessarily during his presidency . Jimmy Carter used
his appearance on January 20 , 1980 , to announce the United States ' boycott of the 1980 Summer Olympics . Ronald Reagan appeared seven times before being
elected president , but did not appear during his presidency . Bill Clinton was the guest for the 50th anniversary broadcast on November 9 , 1997 . The February
8 , 2004 , interview with George W. Bush was conducted in the Oval Office at the White House .
</item 4>

<item 5>
Meet the Press
Archived from the original on 2007 - 11 - 21 . ^ Jump up to : `` Martha Rountree : Radio / Television Producer , Writer , Host '' . shemadeit.org . Paley Center
for Media . Archived from the original on 2016 - 03 - 04 . Jump up ^ `` Meet the Press - Crdits '' . NBCUniversal . Retrieved July 31 , 2017 . Jump up ^ `` The
Sounds of War '' . Slate. April 2003 . Jump up ^ `` Meet the Press : Cast & Details '' . TV Guide . Retrieved December 30 , 2008 . Jump up ^ `` About Meet The
Press '' . MSNBC.com . Retrieved December 30 , 2008 . ^ Jump up to : `` Meet the Press : U.S. Public Affairs / Interview '' . Museum of Broadcast Communications
. Archived from the original on September 25 , 2012 . ^ Jump up to : `` Chuck Todd Takes Helm of ' Meet the Press ' '' . NBC News .
</item 5>

<item 6>
Meet the Press
, '' and occasionally would ask panelists , `` How ' bout those Sabres ? '' if Buffalo 's NHL hockey team was doing well . Spoofs of the show featured in a
recurring sketch on Saturday Night Live often reflected his impromptu additions in support of the two professional sports franchises . By 2006 , Meet the Press
was the highest - rated program among the Sunday morning talk shows . Russert died on June 13 , 2008 , of a sudden coronary thrombosis ( caused by a cholesterol
plaque rupture ) . Former NBC Nightly News anchor Tom Brokaw hosted a special edition of Meet the Press dedicated to the life of Russert on June 15 , 2008 , in
which Russert 's chair was left empty as a tribute . Guest moderators ( edit ) Andrea Mitchell ( from August 15 , 2004 ) After Russert ( edit ) Mark Whitaker
was named by NBC News as the division 's Washington D.C. Bureau Chief and was given `` executive oversight '' of Meet the Press .
</item 6>

<item 7>
Meet the Press
This section , in the next two paragraphs , needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2014 ) ( Learn how and when to remove this template message ) Meet the Press was
originally presented as a 30 - minute press conference with a single guest and a panel of questioners . Its first guest was James Farley , who served as
Postmaster General , Democratic National Committee chairman and campaign manager to Franklin Delano Roosevelt under the first two terms of the New Deal
Administration . Creator Rountree served as its first host , the program 's only female moderator to date . She stepped down on November 1 , 1953 , and was
succeeded by Ned Brooks , who remained as moderator until his retirement on December 26 , 1965 . Spivak became the moderator on January 1 , 1966 , moving up
from his role as a permanent panelist . He retired on November 9 , 1975 , on a special one - hour edition that featured , for the first time , a sitting
president , Gerald Ford , as guest .
</item 7>

<item 8>
Meet the Press
Lauer ( co -- anchor ) Savannah Guthrie ( co -- anchor ) Al Roker ( weather anchor ) Carson Daly ( orange room anchor ) Hoda Kotb ( co-anchor and fourth hour co
-- host ) Kathie Lee Gifford ( fourth hour co -- host ) Megyn Kelly ( host of Megyn Kelly Today ) Natalie Morales ( west coast anchor ) Weekend Today Sheinelle
Jones ( Saturday co-anchor ) Craig Melvin ( Saturday co-anchor ) Willie Geist ( Sunday anchor ) Dylan Dreyer ( weather anchor ) Early Today Frances Rivera (
anchor ) Bill Karins ( weather ) Meet the Press Chuck Todd ( moderator ) Andrea Mitchell ( substitute moderator ) Dateline Lester Holt ( anchor ) Andrea Canning
Hoda Kotb Josh Mankiewicz Natalie Morales Keith Morrison Dennis Murphy Maria Shriver Kate Snow Chief correspondents Rehema Ellis ( chief education correspondent
) Richard Engel ( chief foreign correspondent ) Savannah Guthrie ( chief legal correspondent ) Hallie Jackson ( chief White House correspondent ) Bill Karins (
chief meteorologist ) Andrea Mitchell ( chief foreign affairs correspondent ) Bill Neely ( chief global correspondent ) Anne Thompson ( chief environmental
affairs correspondent ) Chuck Todd ( political director ) Pete Williams ( chief justice correspondent ) Senior correspondents Cynthia
</item 8>

<item 9>
Meet the Press
I 'm sure part of them was thinking , ' Why do n't we just make it a variety show ? ' '' On August 14 , 2014 , Turness announced that Chuck Todd , NBC 's chief
White House correspondent , would take over the role of moderator on September 7 , 2014 . Meet the Press Daily ( edit ) On September 28 , 2015 , Meet the Press
Daily , hosted by Chuck Todd , debuted on MSNBC . High - definition Broadcasting ( edit ) The set utilized from March 17 , 1996 , to April 25 , 2010 , had been
designed as an experimental set for high - definition broadcasting ; several editions of the program ( including the first broadcast of a regular series on a
major television network in HD ) had aired in the format in the 1990s over experimental HD station WHD - TV in Washington , D.C. Despite this , the program
continued to be transmitted in 480i standard definition over the NBC network itself .
</item 9>

<item 10>
Meet the Press
affairs correspondent ) Chuck Todd ( political director ) Pete Williams ( chief justice correspondent ) Senior correspondents Cynthia McFadden ( senior legal &
investigative correspondent ) Special correspondents / anchors Tom Brokaw Martin Fletcher ( Tel Aviv ) Ben Fogle ( London ) Jenna Bush Hager Maria Shriver
Meredith Vieira Brian Williams ( MSNBC breaking news anchor ; NBC News fill - in breaking news anchor ) Correspondents Miguel Almaguer ( Universal City ) Peter
Alexander ( Washington , D.C. ) Ron Allen Lisa Bloom ( legal correspondent ) Jean Chatzky ( financial editor ) Andrea Canning Tom Costello ( Washington , D.C. )
Bob Dotson Dylan Dreyer ( weather ) Ronan Farrow Madelyn Fernstrom ( diet & health editor ) Joe Fryer ( Universal City ) Joelle Garguilo Stephanie Gosk Kasie
Hunt Hallie Jackson Chris Jansing ( MSNBC Senior National Correspondent ) Jinah Kim Jim Maceda ( London ) Craig Melvin Kelly O'Donnell ( Capitol Hill
Correspondent ) Morgan Radford Jacob Rascon Jeff Rossen ( national investigative correspondent ) Kerry Sanders ( Miami ) Janet Shamlian ( Texas ) Kate Snow
Harry Smith Jacob Soboroff Katy Tur ( New York ) Kristen Welker
</item 10>

<item 11>
Meet the Press
Bureau Chief and was given `` executive oversight '' of Meet the Press . Interim Brokaw era ( edit ) NBC Nightly News anchor Brian Williams acted as moderator
of the first show following the June 15 tribute to Russert , with the same guests and subject matter that Russert was planning for when he died . Following
Russert 's death , Tom Brokaw was named the interim moderator through the 2008 general elections . Brokaw followed Russert 's tradition by signing off with ``
We 'll be back next Sunday because if it 's Sunday , it 's Meet the Press '' ( a sign - off that would continue to be used by his successors as moderator ) . In
September of that year , the show was presented with limited commercial interruption . On August 10 , David Gregory moderated the panel discussion during the
second half - hour of the broadcast , while Brokaw anchored the first half - hour from the site of the Summer Olympics in Beijing . The following week on August
17 , he moderated the entire broadcast .
</item 11>

<item 12>
Meet the Press
msnbc.com . May 2 , 2010 . Jump up ^ `` THE DEMOCRATS IN ATLANTA ; Today 's Schedule '' . The New York Times . July 17 , 1988 . Retrieved November 3 , 2013 .
Jump up ^ Tim O'Shei ( August 1999 ) . `` Tim Russert : Sharing Buffalo with America -- Part II '' . Living Primetime . Jump up ^ `` January 18 , 2004 -- Meet
the Press '' . msnbc.com . January 18 , 2004 . Jump up ^ `` January 25 , 2004 -- Meet the Press '' . msnbc.com . January 25 , 2004 . Jump up ^ `` February 1 ,
2004 -- Meet the Press '' . msnbc.com . February 1 , 2004 . Jump up ^ `` February 8 , 2004 -- Meet the Press '' . msnbc.com . February 8 , 2004 . Jump up ^ ``
Transcript for July 25 -- Meet the Press '' . msnbc.com .
</item 12>

<item 13>
Meet the Press
The next week , Bill Monroe , previously a weekly panelist like Spivak had been years before , took over as moderator and stayed until June 2 , 1984 . For the
next seven and a half years , the program then went through a series of hosts as it struggled in the ratings against ABC 's This Week with David Brinkley .
Roger Mudd and Marvin Kalb , as co-moderators , followed Monroe for a year , followed by Chris Wallace ( who would later to go on to a much longer run as host
of the rival program Fox News Sunday ) from 1987 to 1988 . Garrick Utley , then hosting Weekend Today , concurrently hosted Meet the Press from 1989 through
December 1 , 1991 . All this occurred despite the increasing ratings of NBC News ' other programs ( and those of the network generally ) during that period .
The program originally aired at noon Eastern Time every Sunday , before moving to a 9 : 00 a.m. slot by the early 1990s . Under Russert ( edit ) Meet the Press
logo used from September 10 , 1995 to June 2008 .
</item 13>

<item 14>
Meet the Press
It originates from NBC 's bureau in Washington , D.C. The longevity of Meet the Press can be illustrated in consideration of the fact that the program debuted
during what was only the second official `` network television season '' for American television . One historical landmark of the program is that it was the
first on which a sitting U.S. President , Gerald Ford , appeared on a live television network news program , which occurred on the November 9 , 1975 broadcast .
The program has been hosted by 12 different moderators to date , beginning with creator Martha Rountree . The show 's moderator since 2014 is Chuck Todd , who
also serves as political director for NBC News . Currently , the hour - long program airs in most markets on Sundays at 9 : 00 a.m. live in the Eastern Time
Zone and on tape delay elsewhere . Meet the Press is also occasionally pre-empted due to network coverage of sports events held outside of the U.S. The program
is also rebroadcast on Sundays at 2 : 00 p.m. , and Mondays at 2 : 00 a.m. and sometimes 4 : 00 a.m.
</item 14>

<item 15>
Meet the Press
The following week on August 17 , he moderated the entire broadcast . It was also reported on December 1 , 2008 , that the December 7 broadcast would be Brokaw
's last , with Gregory becoming the new permanent host the following Sunday . Under Gregory ( edit ) David Gregory began his tenure as moderator on December 14
, 2008 . Four days after Gregory 's first regular broadcast , on December 18 , NBC News political director Chuck Todd was named contributing editor of Meet the
Press . Throughout Gregory 's tenure as moderator , Meet the Press experienced significant ratings declines . In the final three months of 2013 , the program
placed third among the Sunday morning talk shows in total viewership , behind CBS 's Face the Nation and ABC 's This Week for the first time since 1992 ; it
also experienced the lowest ratings in the show 's entire history among the key 25 - to - 54 age viewing demographic during this period . NBC management became
uncertain as to the future direction of the program .
</item 15>

<item 16>
Meet the Press
NBC News . Retrieved August 14 , 2014 . Jump up ^ David Paul Kuhn ( 2008 - 06 - 13 ) . `` Memorable Tim Russert moments '' . Politico . Retrieved 2008 - 06 - 14
. Jump up ^ `` 60 Years Ago in News History : America Meets the Press '' . Newseum . Archived from the original on November 17 , 2008 . Jump up ^ `` American
Mercury Sold to L.E. Spivak '' . The New York Times . January 23 , 1935 . Retrieved 2017 - 08 - 02 . Jump up ^ `` Fast facts about the longest - running program
in TV history '' . MSNBC.com . Jump up ^ `` In the Hot Seat '' . The Washington Post . May 23 , 2004 . Retrieved May 12 , 2010 . Jump up ^ `` Tim Russert 's
Commencement Address -- CUA Office of Public Affairs '' . Jump up ^ `` Tim Russert hits ratings milestone '' . USA Today .
</item 16>

<item 17>
Meet the Press
Russert interviews General Peter Pace in 2006 . Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C.
, bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming
the longest serving moderator in the program 's history . Under Russert , the program was expanded to one hour and became less of a televised press conference ,
focusing more on Russert 's questions and comments ; Russert also engaged in longer in - depth interviews and hosted panels of experts to discuss the topics
featured in that week 's broadcast . Russert signed off each edition by saying , `` That 's all for today . We 'll be back next week . If it 's Sunday , it 's
Meet the Press . '' During the professional football season , Russert , a native of Buffalo , New York , and an avid fan of the Buffalo Bills , sometimes added
, `` Go Bills ! , '' and occasionally would ask panelists , `` How ' bout those Sabres ? ''
</item 17>

<item 18>
Meet the Press
On May 2 , 2010 , Meet the Press became the last NBC News program to convert to high definition , and unveiled a new set consisting of large video screens
mostly used to display Washington scenery , satellite interview subjects and moderator and subject talking points , along with graphics produced for the format
. Moderators ( edit ) The following is the list of moderators for Meet the Press : Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966
-- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley
1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present On - remote broadcasts ( outside D.C. studios ) (
edit ) Date Location Event / Reason July 17 , 1988 Atlanta , Georgia 1988 Democratic National Convention August 14 , 1988 New Orleans ,
</item 18>

<item 19>
Meet the Press
NBC management became uncertain as to the future direction of the program . A new set was introduced on May 2 , 2010 , featuring video screens and library -
style bookshelves ; David Gregory would preview the guests to be featured during each week 's broadcast using a large video screen . Different , modified intro
music was also introduced , with the Meet the Press theme music in a shorter `` modernized ( style ) ... the beginning repeated with drum beats '' ( see `` High
- definition broadcasting '' below for additional information ) . Transition to Todd ( edit ) U.S. President Barack Obama participates in an interview with Todd
in the Cabinet Room of the White House ; September 6 , 2014 . In response to declining viewership , rumors surfaced in August 2014 that Gregory would be
replaced as the program 's moderator . NBC News President Deborah Turness apparently had held discussions with Jon Stewart ( host of Comedy Central 's satirical
news program The Daily Show ) to replace Gregory , which Stewart later confirmed in a Rolling Stone interview , saying , `` My guess is they were casting as
wide and as weird a net as they could .
</item 19>

<item 20>
Meet the Press
Camera setup Multi-camera Running time 30 minutes ( 1947 -- 1992 ) 52 minutes ( 1992 -- present ) Production company ( s ) NBC News Productions Release Original
network NBC Picture format 480i ( 4 : 3 SDTV ) ( 1947 -- 2010 ) 720p ( 4 : 3 SDTV ) ( 1996 -- 2010 ) 1080i ( 16 : 9 HDTV ) ( 2010 -- present ) Original release
November 6 , 1947 ( 1947 - 11 - 06 ) -- present External links Website www.nbcnews.com/meet-the-press Meet the Press is a weekly American television news /
interview program broadcast on NBC . It is the longest - running program in television history , though the current format bears little resemblance to the debut
episode on November 6 , 1947 . Meet the Press specializes in interviews with leaders in Washington , D.C. , across the country and even the world on issues of
politics , economics , foreign policy and other public affairs , along with panel discussions that provide opinions and analysis . It originates from NBC 's
bureau in Washington , D.C.
</item 20>
=== END ITEM id=fce8d63731028db4 ===

=== ITEM id=97b927a68414a808 ===
Gold sentences and facts:
Sentence 0: Taxpayers in the United States may face various penalties for failures related to Federal , state , and local tax matters . The Internal Revenue Service ( IRS ) is primarily responsible for charging these penalties at the Federal level . The IRS can assert only those penalties specified imposed under Federal tax law . State and local rules vary widely , are administered by state and local authorities , and are not discussed herein .
  Fact 0.0: Taxpayers in the United States may face various penalties for failures related to federal tax matters
  Fact 0.1: Taxpayers in the United States may face various penalties for failures related to state tax matters
  Fact 0.2: Taxpayers in the United States may face various penalties for failures related to local tax matters
  Fact 0.3: The Internal Revenue Service (IRS) is primarily responsible for charging these penalties at the federal level
  Fact 0.4: The IRS can assert only those penalties specified under federal tax law
  Fact 0.5: State and local tax penalty rules vary widely
  Fact 0.6: State and local tax penalty rules are administered by state and local authorities
  Fact 0.7: State and local tax penalty rules are not discussed in the source text

Retrieved items:
<item 1>
IRS penalties
Internal Revenue Code , ranging in severity which is reflected in the amount of the applicable fines . Contents ( hide ) 1 Underestimate and late payment
penalties 2 Penalties for failure to timely file returns or timely pay tax 3 Accuracy related penalties 4 Penalties in connection with information returns 5 100
% penalty on unpaid withholding taxes 6 Penalties for failure to provide foreign information 7 Excise taxes as penalties 8 Tax fraud penalties 9 Tax adviser
penalties 10 Judicial appeal of penalties 11 Further reading 12 References Underestimate and late payment penalties ( edit ) Taxpayers are required to have
withholding of tax or make quarterly estimated tax payments before the end of the tax year . Because accurate estimation requires accurate prediction of the
future , taxpayers sometimes underestimate the amount due . The penalty for paying too little estimated tax or having too little tax withheld is computed with
interest on the amount that should have been , but was not , paid . Where a taxpayer has filed an income or excise tax return that shows a balance due but does
not pay that balance by the due date of the return ( without extensions ) , a different charge applies .
</item 1>

<item 2>
IRS penalties
This penalty of 20 % or 40 % of the increase in tax is due in the case of substantial understatement of tax , substantial valuation misstatements , transfer
pricing adjustments , or negligence or disregard of rules or regulations . For example , a valuation overstatement can result in a 30 % penalty on the amount of
tax owed . Special rules apply for each of these types of errors under which the penalty may be waived . Penalties in connection with information returns ( edit
) Certain types of returns , called `` information returns , '' do not require payment of tax . These include forms filed by employers to report wages ( Form W
- 2 ) and businesses to report certain payments ( Form 1099 series instructions ) . The penalty for failures related to these forms is a dollar amount per form
not timely filed , and the amount of penalty increases with the degree of lateness . The current maximum penalty for these forms is $50 . Many of the forms must
be filed electronically , and filing on paper is considered non-filing . Late filing of returns of partnership income ( Form 1065 ) can result in penalties of
$195 per month per partner , up to a maximum of 12 months .
</item 2>

<item 3>
United Kingdom corporation tax
Retrieved 12 April 2007 Jump up ^ Income Tax Personal Allowances and Reliefs 1973 -- 74 to 1989 -- 90 ( PDF ) Archived 6 February 2007 at the Wayback Machine. ,
HMRC . Retrieved 9 April 2007 ^ Jump up to : Company Taxation Manual CTM20070 -- ACT : general : qualifying and non-qualifying distributions , HMRC . Retrieved
12 April 2007 Jump up ^ Budget 1997 Archived 20 March 2007 at the Wayback Machine. , HM Treasury . Retrieved 25 April 2007 Jump up ^ Field , Frank ( 1 April
2007 ) . `` The great pension swindle '' . Sunday Times . Retrieved 9 May 2007 . ( subscription required ) Jump up ^ Company Taxation Manual CTM18250 -- Shadow
ACT : outline of the scheme , HMRC . Retrieved 17 April 2007 ^ Jump up to : Company Taxation Manual CTM92505 -- CTSA : quarterly instalments : legislation ,
HMRC .
</item 3>

<item 4>
IRS penalties
This charge has two components : an interest charge , computed as described above , and second a penalty of 0.5 % per month applied to the unpaid balance of tax
and interest . The 0.5 % penalty is capped at 25 % of the total unpaid tax . The underestimate penalty and interest on late payment are automatically assessed .
Penalties for failure to timely file returns or timely pay tax ( edit ) Penalty for Failure to Timely File Return : If a taxpayer is required to file an income
or excise tax return and fails to timely do so , a late filing penalty may be assessed . The penalty is 5 % of the amount of unpaid tax per month ( or partial
month ) the return is late , up to a maximum of 25 % . A minimum penalty of $205 may apply for returns over 60 days late . The minimum penalty is the lesser of
$205 or 100 % of the tax due on the return .
</item 4>

<item 5>
IRS penalties
Clair , 45 Amer . Fed . Tax Rep. 2d 80 - 1528 , 80 - 1 U.S. Tax Cas . ( CCH ) ¶ 9364 , ( N.D. Texas 1980 ) , in which the court upheld seizure of the taxpayer
's personal residence for failure to pay over withholding taxes payable by the company . Jump up ^ 26 USC 6038 . Jump up ^ 26 USC 6038A . Jump up ^ 26 USC 6689
. Jump up ^ 26 USC 6677 . Jump up ^ 26 USC 6038B . Jump up ^ Subtitle D of 26 USC . Jump up ^ Manufacturers Taxes , IRS Jump up ^ 26 USC 4971 - 4980G Jump up ^
26 USC 4911 , 4912 and 26 USC 4940 - 4948 . Jump up ^ 26 USC 7301 - 7328 . Jump up ^ 26 USC 7201 - 7217 . Jump up ^ 26 USC 6702 26 USC 6673 .
</item 5>

<item 6>
IRS penalties
The late filing penalty may be waived or abated on showing of reasonable cause for failure . The failure to file penalty is imposed and starts to accrue
interest from the due date of the return . The failure to pay penalty is imposed when a taxpayer pays the taxes after payment was due , computed from the date
prescribed for paying the tax . The Internal Revenue Service advises that if the taxpayer wants to compute the penalty for failure to timely file and the
penalty for failure to timely pay the tax shown on the return , or the interest , and to pay those items at the time the return is filed , the taxpayer can ``
identify and enter the amount in the bottom margin '' on the second page of Form 1040 . The IRS advises that the taxpayer `` not include interest or penalties (
other than the estimated tax penalty ) '' in the `` Amount Owed '' line of the form . Accuracy related penalties ( edit ) If amounts reported on an income tax
return are later adjusted by the IRS and a tax increase results , an additional penalty may apply .
</item 6>

<item 7>
IRS penalties
Willis , Hoffman , et al , South - Western Federal Taxation , 2009 Edition ISBN 978 - 0 - 324 - 66052 - 4 , pages 26 -- 13 through 26 - 19 . References ( edit )
Jump up ^ Most of the penalty rules are in Chapters 68 through 75 of the Internal Revenue Code , sections 6651 through 7344 . 26 USC Subtitle F . Jump up ^ Alan
J. Tarr , J.D. , LL. M. ( Taxation ) & Pamela Jensen Drucker , J.D. , LL. M. ( Taxation ) , Civil Tax Penalties , U.S. Income Portfolios , Vol. 634 ( 2d ed.
2012 ) , Bloomberg BNA . Jump up ^ 26 USC 6654 . Jump up ^ 26 USC 6651 ( a ) ( 3 ) . Jump up ^ See IRS Tax Topic 653 . Jump up ^ 26 USC 6651 ( a ) ( 1 ) .
</item 7>

<item 8>
IRS penalties
Penalties may be monetary or may involve forfeiture of property . Criminal penalties may include jail time , but are imposed only by a federal judge after a
defendant is convicted . Most monetary penalties are based on the amount of tax not properly paid . Penalties may increase with the period of nonpayment . Some
penalties are fixed dollar amounts or fixed percentages of some measure required to be reported . Excise taxes used as penalties are imposed in the Code
sections relating to particular kinds of transactions . Some penalties may be waived or abated where the taxpayer shows reasonable cause for the failure .
Penalties apply for failures to file income tax returns or information returns , or for filing incorrect returns . Some penalties may be very minor . Penalties
apply for certain types of errors on tax returns , and may be substantial . Some penalties are imposed as excise taxes on particular transactions . Certain
other penalties apply for other types of failures . Certain acts may result in forfeiture of property of the taxpayer . There are over 150 kinds of civil
penalties in the U.S. Internal Revenue Code , ranging in severity which is reflected in the amount of the applicable fines .
</item 8>

<item 9>
United Kingdom corporation tax
Retrieved 16 April 2007 Jump up ^ Budget 1999 Archived 6 June 2007 at the Wayback Machine. , HM Treasury . Retrieved 19 April 2007 Jump up ^ IR19 : Help for
Small Companies Archived 28 September 2007 at the Wayback Machine. , HM Treasury . Retrieved 9 April 2007 Jump up ^ Budget 2002 Archived 22 April 2007 at the
Wayback Machine. , HM Treasury . Retrieved 19 April 2007 Jump up ^ Budget 2002 ( PDF ) Archived 11 June 2007 at the Wayback Machine . s1. 20 , The Stationery
Office . Retrieved 9 April 2007 Jump up ^ Toyne , Sarah ( 16 March 2004 ) . `` Stuck in the Chancellor 's loophole '' . BBC . Retrieved 9 May 2007 . ^ Jump up
to : Lewis , Paul ( 13 December 2003 ) . `` Tax ' time bomb ' for self - employed '' . BBC . Retrieved 9 May 2007 .
</item 9>

<item 10>
IRS penalties
Penalty for Failure to Timely Pay Tax : If a taxpayer fails to pay the balance due shown on the tax return by the due date ( even if the reason of nonpayment is
a bounced check ) , there is a penalty of 0.5 % of the amount of unpaid tax per month ( or partial month ) , up to a maximum of 25 % . Penalty for Failure to
Timely Pay After Issuance of Notice : If a taxpayer fails to pay any additional tax assessed by the IRS ( usually as a result of an audit ) the taxpayer may be
liable for a penalty equal to 0.5 % for each month ( or partial month ) during which the failure continues , if the amount is not paid within 21 calendar days
after the date of an IRS notice demanding the payment . If both the failure to file and the failure to pay penalties apply during the same month , then the
failure to file penalty is reduced by 0.5 % each month . The 25 % cap above applies to the 5 % late filing penalty and the 0.5 % late payment penalty together .
The late filing penalty may be waived or abated on showing of reasonable cause for failure .
</item 10>

<item 11>
United Kingdom corporation tax
These 4.7 % of active companies are responsible for 75 % of all corporation tax receipts . Around 224,000 companies paid the small companies rate , with 34,000
benefiting from marginal relief . 264,000 were in the starting rate , with 269,000 benefiting from the lower band of marginal relief . The total revenue was £
41.9 bn from 831,885 companies . Only 23480 companies had a liability in excess of £ 100,000 . HM Revenue and Customs powers of enquiry ( edit ) HMRC has one
year from the normal filing date , which is itself one year after the end of the period of account , to open an enquiry into the return . This period is
extended if the return is filed late . The enquiry continues until all issues that HMRC wish to enquire about a return are dealt with . However , a company can
appeal to the Commissioners of Income Tax to close an enquiry if they feel there is undue delay . If either side disputes the amount of tax that is payable ,
they may appeal to either the General or Special Commissioners of Income Tax .
</item 11>

<item 12>
IRS penalties
Some of these taxes require purchase of tax stamps or other evidence of advance payment of tax . Some require collection of the tax by retailers . An assortment
of penalties apply to manufacturers and retailers not complying with the particular rules . In addition , certain penalties are imposed in the form of an excise
tax . Pension and benefit plans must pay a tax for a variety of failures . Charities and private foundations must pay an excise tax on prohibited transactions
and other failures . Tax fraud penalties ( edit ) Intentional filing of materially false tax returns is a criminal offence . A person convicted of committing
tax fraud , or aiding and abetting another in committing tax fraud , may be subject to forfeiture of property and / or jail time . Conviction and sentencing is
through the court system . Responsibility for prosecution falls to the U.S. Department of Justice , not the Internal Revenue Service . Penalties may be assessed
against tax protesters who raise arguments that income tax laws are not valid , or who otherwise file frivolous returns or court petitions .
</item 12>

<item 13>
IRS penalties
IRS penalties - wikipedia IRS penalties Jump to : navigation , search This article is part of a series on Taxation in the United States of America Federal
taxation ( show ) Alternative minimum tax Capital gains tax Corporate tax Estate tax Excise tax Gift tax Income tax Payroll tax Internal Revenue Service ( IRS )
Internal Revenue Code ( IRC ) IRS tax forms Revenue by state History Constitutional authority Taxpayer standing Court Protest Evasion State and local taxation (
show ) State income tax Property tax Sales tax Use tax Land value tax State tax levels Federal tax reform ( show ) Automated payment transaction tax 9 -- 9 -- 9
Competitive Tax Plan Efficient Taxation of Income FairTax Flat tax Hall -- Rabushka flat tax Kemp Commission Taxpayer Choice Act USA Tax Value added tax Border
- adjustment tax United States portal Taxpayers in the United States may face various penalties for failures related to Federal , state , and local tax matters
. The Internal Revenue Service ( IRS ) is primarily responsible for charging these penalties at the Federal level . The IRS can assert only those penalties
specified imposed under Federal tax law . State and local rules vary widely , are administered by state and local authorities , and are not discussed herein .
</item 13>

<item 14>
IRS penalties
U.S. corporations more than 25 % owned , directly or indirectly , by foreign persons must file Form 5472 to report such ownership and all transactions with
related parties . Failure to timely file carries a $10,000 penalty per required form . This penalty may be increased by $10,000 per month per form for continued
failure to file . In addition , taxpayers who fail to report changes in foreign taxes used as credits against Federal income tax may be subject to penalties .
U.S. citizen or resident taxpayers ( including entities ) who are beneficiaries of a foreign trust or make transfers of property to a foreign trust must report
information about the transfer and the trust or corporation . Failure to timely report on Form 3520 or Form 3520 - A may result in penalties of up to 35 % .
Similar transferors to foreign corporations failing to file Form 926 may face penalties of 10 % of the value of the transfer , up to $100,000 . Excise taxes as
penalties ( edit ) Federal excise taxes are imposed on a variety of goods and services . Some of these taxes require purchase of tax stamps or other evidence of
advance payment of tax .
</item 14>

<item 15>
IRS penalties
Jump up ^ 26 USC 6651 ( a ) ( 1 ) . Jump up ^ IRC § 6651 ( a ) ( 1 ) Jump up ^ IRC § 6651 ( a ) ( 2 ) Jump up ^ `` 1040 ( 2015 ) '' . Internal Revenue Service .
Retrieved June 28 , 2016 . Jump up ^ 26 USC 6662 . Jump up ^ 26 USC 6721 . Jump up ^ 26 CFR 301 - 6721 - 1 ( a ) ( 2 ) ( ii ) . Jump up ^ 26 USC 6698 . Jump up
^ 26 USC 6699 . Jump up ^ Technically , the Form 1120S is an income tax return , not an information return . Jump up ^ 26 USC 3101 - 3406 . Jump up ^ 26 USC
6672 . Jump up ^ 26 USC 3504 . Jump up ^ See , e.g. , United States v. St. Clair , 45 Amer . Fed . Tax Rep.
</item 15>

<item 16>
IRS penalties
Tax adviser penalties ( edit ) Penalties also apply to people who promote tax shelters or who fail to maintain and disclose lists of reportable transactions
their customers or clients for those transactions . These monetary penalties can be severe . Judicial appeal of penalties ( edit ) Most penalties are subject to
judicial review . However , the courts rarely modify assessment of the penalties and interest for underestimate or late payment . Further reading ( edit )
Meldman , Robert E. , Federal Taxation Practice and Procedure , ISBN 978 - 0 - 8080 - 1647 - 2 , Chapters 9 and 18 Shafiroff , Ira L. , Internal Revenue Service
Practice and Procedure Deskbook , Kindle edition ( no ISBN ) , or hardcover ISBN 978 - 0 - 87224 - 109 - 1 Pratt , Kulsrud , et al , Federal Taxation , 2006
Edition ISBN 978 - 0 - 7593 - 5175 - 2 , pages 2 -- 6 through 2 - 15 .
</item 16>

<item 17>
United Kingdom corporation tax
Appeals on points of law may be made to the High Court ( Court of Session in Scotland ) , then the Court of Appeal , and finally , with leave , to the House of
Lords . However , decisions of fact are binding and can only be appealed if no reasonable Commissioner could have made that decision . Once an enquiry is closed
, or the time for opening an enquiry has passed , HMRC can only re-open a prior year if they become aware of an issue which they could not reasonably have known
about at the time , or in instances of fraud or negligence . In fraud or negligence cases , they can re-open cases from up to 20 years ago . After an HMRC
enquiry closes , or after final determination of an issue by the courts , the taxpayer has 30 days to amend their return , and make additional claims and
elections , if appropriate , before the assessment becomes final and conclusive . If there is no enquiry , the assessment becomes final and conclusive once the
period in which the Revenue may open an enquiry passes . Relief from double taxation ( edit ) There is a risk of double taxation whenever a company receives
income that has already been taxed .
</item 17>

<item 18>
IRS penalties
Jump up ^ 26 USC 6702 26 USC 6673 . Jump up ^ 26 USC 6700 . Jump up ^ 26 USC 6707A . Jump up ^ See the discussions in IRS Publication 5 . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=IRS_penalties&oldid=806448986 '' Categories : Taxation in the United States Tax evasion in the United States Talk
Contents About Wikipedia Add links This page was last edited on 22 October 2017 , at 02 : 49 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
United Kingdom corporation tax
If a company fails to submit a return by then , it is liable to penalties . HMRC may then issue a determination of the tax payable , which can not be appealed
-- however , in practice they wait until a further six months have elapsed . Also , the most common claims and elections that may be made by a company have to
be part of its tax return , with a time limit of two years after the end of the accounting period . This means that a company submitting its return more than
one year late suffers not only from the late filing penalties , but also from the inability to make these claims and elections . From 2004 there has been a
requirement for new companies to notify HM Revenue & Customs of their formation , although HMRC receives notifications of new company registrations from
Companies House . Companies will then receive an annual notice CT603 , approximately 1 -- 2 months after the end of the company 's financial period , notifying
it to complete an annual return . This must also include the company 's annual accounts , and possibly other documents , such as auditors ' reports , that are
required for certain companies .
</item 19>

<item 20>
IRS penalties
Similar penalties may apply to an income tax return ( Form 1120S ) for an S corporation return . 100 % penalty on unpaid withholding taxes ( edit ) Employers
are required to withhold income and social security taxes from wages paid to employees , and to pay these amounts promptly to the government . A penalty of 100
% of the amount not paid over ( plus liability for paying the withheld amounts ) may be collected without judicial proceedings from each and every person who
had custody and control of the funds and did not make the payment to the government . This applies to company employees and officers as individuals , as well as
to companies themselves . There have been reported cases of the IRS seizing houses of those failing to pay over employee taxes . Penalties for failure to
provide foreign information ( edit ) Taxpayers who are shareholders of controlled foreign corporations must file Form 5471 with respect to each such controlled
foreign corporation . Penalties for failure to timely file are $10,000 to $50,000 per form , plus possible loss of foreign tax credits . U.S.
</item 20>
=== END ITEM id=97b927a68414a808 ===
