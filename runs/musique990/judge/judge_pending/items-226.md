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

=== ITEM id=c706b93389181526 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 0.6: Rhino Entertainment Company handles the re-issues of Warner Bros. Records.
  Fact 0.7: The genre of Warner Bros. Records is listed as Various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records has the official website warnerbrosrecords.com.
Sentence 1: ``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975 studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double - LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on April 22, 1991.
  Fact 1.0: 'Til I Gain Control Again is a country song.
  Fact 1.1: 'Til I Gain Control Again was written by Rodney Crowell.
  Fact 1.2: 'Til I Gain Control Again was originally recorded by Emmylou Harris in 1975.
  Fact 1.3: 'Til I Gain Control Again was included on Emmylou Harris's 1975 studio album Elite Hotel.
  Fact 1.4: Alison Krauss performed 'Til I Gain Control Again in 2016.
  Fact 1.5: Alison Krauss's 2016 performance was part of a tribute album to Emmylou Harris titled The Life & Songs of Emmylou Harris.
  Fact 1.6: Willie Nelson covered 'Til I Gain Control Again on his Greatest Hits (& Some That Will Be).
  Fact 1.7: Greatest Hits (& Some That Will Be) is a compilation album by country artist Willie Nelson.
  Fact 1.8: Greatest Hits (& Some That Will Be) was released in 1981 as a double-LP.
  Fact 1.9: Crystal Gayle covered 'Til I Gain Control Again in 1982.
  Fact 1.10: Blue Rodeo covered 'Til I Gain Control Again in 1993.
  Fact 1.11: Rodney Crowell recorded his own version of 'Til I Gain Control Again.
  Fact 1.12: Rodney Crowell's version was on his 1981 self-titled album.
  Fact 1.13: Van Morrison covered 'Til I Gain Control Again.
  Fact 1.14: Van Morrison's cover was on his Pay the Devil album.
  Fact 1.15: The Pay the Devil album was released in 2006.
  Fact 1.16: The gothic band This Mortal Coil covered 'Til I Gain Control Again.
  Fact 1.17: This Mortal Coil's cover was on their album Blood.
  Fact 1.18: The album Blood by This Mortal Coil was released on April 22, 1991.
Sentence 2: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson. When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
  Fact 2.0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell.
  Fact 2.1: Ain't Living Long Like This was released in 1978 by Warner Bros. Records.
  Fact 2.2: Ain't Living Long Like This failed to enter the Top Country Albums chart.
  Fact 2.3: The songs 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' were released as singles.
  Fact 2.4: The singles 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' all failed to chart within the top 40.
  Fact 2.5: Ain't Living Long Like This is considered one of Crowell's best and most influential albums.
  Fact 2.6: Brett Hartenbach of Allmusic said the album "not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer".
  Fact 2.7: Most of the songs on Ain't Living Long Like This were later covered by other artists, including The Oak Ridge Boys and Alan Jackson.
  Fact 2.8: When the album was re-released in 2002, the font on the cover was enlarged to make it more legible.

Retrieved items:
<item 1>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 1>

<item 2>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 2>

<item 3>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 3>

<item 4>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 4>

<item 5>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 5>

<item 6>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 6>

<item 7>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 7>

<item 8>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 8>

<item 9>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 9>

<item 10>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 10>
=== END ITEM id=c706b93389181526 ===

=== ITEM id=c843519531022770 ===
Gold sentences and facts:
Sentence 0: Seria is a mukim in the Belait District of Brunei. It is about 169 square kilometres in size. It is located in the north-west of the Belait District, bordering the South China Sea to the north, Mukim Liang to the east, Mukim Labi to the south-east, Mukim Kuala Balai to the south and Mukim Kuala Belait to the west. It has over 27,000 residents made up of various races, including Malays and Chinese. There is also a Nepalese community in Seria, made up of members of the British Army's Brigade of Gurkhas. The British Army occupies two camps in Seria since the 1960s, known as the Medicina Lines and the Tuker Lines. As of March 2007, the "Penghulu" of "Mukim" Seria is Awang Haji Jamail bin Haji Linap who was elected to the office on 12 March 2006.
  Fact 0.0: Seria is a mukim in the Belait District of Brunei.
  Fact 0.1: Seria is about 169 square kilometres in size.
  Fact 0.2: Seria is located in the north-west of the Belait District.
  Fact 0.3: Seria borders the South China Sea to the north.
  Fact 0.4: Seria borders Mukim Liang to the east.
  Fact 0.5: Seria borders Mukim Labi to the south-east.
  Fact 0.6: Seria borders Mukim Kuala Balai to the south.
  Fact 0.7: Seria borders Mukim Kuala Belait to the west.
  Fact 0.8: Seria has over 27,000 residents made up of various races, including Malays and Chinese.
  Fact 0.9: There is a Nepalese community in Seria made up of members of the British Army's Brigade of Gurkhas.
  Fact 0.10: The British Army has occupied two camps in Seria since the 1960s.
  Fact 0.11: The two British Army camps in Seria are known as the Medicina Lines and the Tuker Lines.
  Fact 0.12: As of March 2007, the Penghulu of Mukim Seria is Awang Haji Jamail bin Haji Linap.
  Fact 0.13: Awang Haji Jamail bin Haji Linap was elected to the office of Penghulu of Mukim Seria on 12 March 2006.
Sentence 1: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 1.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 1.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 1.2: The season is called Lose It All because it is the biggest show of this Brunei series.
  Fact 1.3: The season aims to prove to people that they should keep losing weight, whether on the ranch or outside the ranch.
  Fact 1.4: The third season of The Biggest Loser Brunei premiered March 13, 2012.
  Fact 1.5: The third season introduced the new trainer Cristine Phoebe.
  Fact 1.6: Cristine Phoebe replaced Juliana Mikael, who did not return for her third season.
Sentence 2: Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully monetize the format and provide the foundation for financial success enjoyed to this day
  Fact 2.0: Soft rock reached its commercial peak in the mid-to-late 1970s.
  Fact 2.1: Soft rock acts at that peak included Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America, and the reformed Fleetwood Mac.
  Fact 2.2: Fleetwood Mac's album Rumours (1977) was the best-selling album of the decade.
  Fact 2.3: By 1977, some radio stations, such as New York's WTFM and NBC-owned WYNY, had switched to an all-soft rock format.
  Fact 2.4: By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as Journey.
  Fact 2.5: Walter Sabo and his team at NBC brought major personalities from the AM Band to the FM Band.
  Fact 2.6: Walter Sabo and his team at NBC took the format from a background to a foreground listening experience.
  Fact 2.7: Radio personalities Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker were added as major radio stars.
  Fact 2.8: The addition of these radio stars made it possible to fully monetize the format.
  Fact 2.9: The addition of these radio stars provided the foundation for the financial success enjoyed to this day.

Retrieved items:
<item 1>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 1>

<item 2>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 2>

<item 3>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 3>

<item 4>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 5>

<item 6>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 6>

<item 7>
Ali Vincent
Alison "Ali" Vincent is the winner of the of the fitness reality television show "The Biggest Loser", which aired in early 2008. Vincent's in-competition weight
loss of 112 pounds earned her a $250,000 prize, and the first win by a female of a United States "The Biggest Loser" season. Vincent is to be featured as a
spokeswoman in print and television advertisements for fitness center chain 24 Hour Fitness, Biggest Loser ProteinG manufactured by Designer Whey and Infinity
Insurance.
</item 7>

<item 8>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 8>

<item 9>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 9>

<item 10>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 10>

<item 11>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 11>

<item 12>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 12>

<item 13>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 13>

<item 14>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 14>

<item 15>
Winners & Losers
Winners & Losers is an Australian television drama series first broadcast on the Seven Network on 22 March 2011. It was created by the producers of "Packed to
the Rafters" and is aired in the show's former time slot. "Winners & Losers" focuses on the lives of four women living in Melbourne, after they win a large
amount of money in the Oz Lotto. Seven renewed "Winners & Losers" for a second season in July 2011 and it began airing from 26 June 2012. Two months later, it
was announced the series had been renewed for a third season. A fourth season was confirmed on 19 December 2013. A fifth season was confirmed on 3 December
2014.
</item 15>

<item 16>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 16>

<item 17>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 17>

<item 18>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 18>

<item 19>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 19>

<item 20>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 20>
=== END ITEM id=c843519531022770 ===
