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

=== ITEM id=1acf423f8e020704 ===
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
Jump up ^ `` TSORT Song Artist 592 -- The Partridge Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ `` TSORT Album Artist 994 -- The Partridge
Family '' . TSORT.info . Retrieved June 22 , 2010 . Jump up ^ Whitburn , Joel ( 2004 ) . Christmas in the Charts ( 1920 -- 2004 ) . Wisconsin : Record Research
Inc. p. 179 . ISBN 0 - 89820 - 161 - 6 . Jump up ^ Parry , Wayne ( April 10 , 2011 ) . David Cassidy , Danny Bonaduce play Partridge song . Associated Press .
Retrieved 2011 - 04 - 10 . Jump up ^ Coopee , Todd . `` The Partridge Family Game '' . ToyTales.ca . Jump up ^ Shirley , Ian ( 2005 ) . Can Rock & Roll Save the
World ? : An Illustrated History of Music and Comics . SAF Publishing Ltd. p. 88 - 89 .
</item 1>

<item 2>
The Partridge Family
The shows often contrast suburban life with the adventures of a show - business family on the road . After the first season , more of the show 's action takes
place in their hometown than on tour . History ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) ( Learn how and when to remove this template message ) Created
for television by Bernard Slade , the series ' executive producer was Bob Claver . The show was inspired by and loosely based on The Cowsills , a family pop
music group that was famous in the late 1960s . In the show 's early development , the Cowsill children were considered by the producers , but because the
Cowsills were not trained actors and were too old for the roles as scripted , Slade and Claver abandoned that idea . Shirley Jones had already been signed as
mother Shirley Partridge and star of the show . The pilot was filmed in December 1969 . This unaired pilot differs from the pilot broadcast in 1970 .
</item 2>

<item 3>
The Partridge Family
Episodes ( edit ) Main article : List of The Partridge Family episodes Shirley Jones and Ricky Segall , season 4 Production ( edit ) At the end of the first
season , Jeremy Gelbwaks ' family moved out of the Los Angeles area , and the part of Chris was recast with actor Brian Forster . According to David Cassidy ,
Gelbwaks `` had a personality conflict with every person in the cast and the producers '' and especially did not get along with Cassidy or Bonaduce . A dog
named Simone was featured in the first season , but it was phased out during the second season . At the beginning of the fourth season , a four - year - old
neighbor , Ricky Stevens ( Ricky Segall ) , was featured and would sing a children 's song during each episode , but the character was dropped mid-season .
Music ( edit ) Music recorded for the pilot episode was produced by Monkees ' producer Shorty Rogers . Songs for the ongoing series were recorded by music
producer Wes Farrell . The Partridge Family songs heard in the show , and on the several Partridge Family singles and albums , were not performed as seen on -
screen .
</item 3>

<item 4>
The Partridge Family
L-R : Shirley Jones , Jeremy Gelbwaks , Suzanne Crough , Susan Dey , Danny Bonaduce and David Cassidy In the pilot episode , a group of musical siblings in the
fictitious city of San Pueblo , California ( said to be `` 40 miles from Napa County '' in episode 24 , A Partridge By Any Other Name ) convinces their widowed
mother , bank teller Shirley Partridge , to help them out by singing as they record a pop song in their garage . Through the efforts of precocious 10 - year -
old Danny they find a manager , Reuben Kincaid , who helps make the song a Top 40 hit . After more persuading , Shirley agrees that the family can go on tour .
They acquire an old school bus , a 1957 Chevrolet Series 6800 Superior , for touring , paint it with Mondrian - inspired patterns , and head to Las Vegas ,
Nevada for their first live gig at Caesars Palace . Subsequent episodes usually feature the band performing in various venues or in their garage . The shows
often contrast suburban life with the adventures of a show - business family on the road .
</item 4>

<item 5>
The Partridge Family
It ran from September 25 , 1970 , until March 23 , 1974 , on the ABC network as part of a Friday - night lineup , and had subsequent runs in syndication . The
family was loosely based on the real - life musical family The Cowsills , a popular band in the late 1960s and early 1970s . Contents ( hide ) 1 Premise 2
History 3 Cast and characters 3.1 Notable guest stars 4 Episodes 5 Production 5.1 Music 6 Broadcast history 6.1 Ratings 6.2 Syndication 7 Reception 7.1 Awards
and nominations 8 Media 8.1 Discography 8.2 Danny Bonaduce album 8.3 Animated spin - off 8.4 Board game 8.5 Comic books 8.6 Reunion special 8.7 Reunion on Danny
! 8.8 The New Partridge Family 8.9 DVD releases 9 See also 10 Notes 11 References 12 External links Premise ( edit ) The Partridge Family , season 1 .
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
The Partridge Family
The actors pretended while listening to recordings by session musicians who provided the real vocal and instrumental music attributed to The Partridge Family .
Notable guest stars ( edit ) During its four - season run , many actors made guest appearances on the show . Some of them were well known at the time , such as
Morey Amsterdam , John Astin , Carl Ballantine , John Banner , Edgar Buchanan , George Chakiris , Dick Clark ( who later hosted The Other Half from 2001 to 2003
with Danny Bonaduce ) , Jackie Coogan , Howard Cosell , Jodie Foster , Bernard Fox , Ned Glass , James Gregory , Margaret Hamilton , Pat Harrington Jr. , Arte
Johnson , Harvey Lembeck , Art Metrano , Mary Ann Mobley , Harry Morgan , Slim Pickens , Richard Pryor , Barbara Rhoades , William Schallert , Nita Talbot ,
Larry Wilcox , Dick Wilson , and William Windom . Others would later become famous in other roles , such as Meredith Baxter , Richard Bull , Bert Convy , Farrah
Fawcett , Norman Fell , Anthony Geary , Louis Gossett Jr.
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
The Partridge Family
Irving Lippman Camera setup Single - camera Running time 25 minutes Production company ( s ) Screen Gems Television ( 1970 -- 1974 ) Distributor Columbia
Pictures Television ( 1974 -- 84 ; 1989 -- 96 ) DFS Program Exchange ( 1984 -- 87 ) The Program Exchange ( 1987 -- 89 ) Columbia TriStar Television ( 1996 --
2002 ) Sony Pictures Television ( 2002 -- present ) Release Original network ABC Audio format Monaural Original release September 25 , 1970 ( 1970 - 09 - 25 )
-- March 23 , 1974 ( 1974 - 03 - 23 ) Chronology Related shows Getting Together Goober and the Ghost Chasers Partridge Family 2200 A.D. The Partridge Family is
an American musical sitcom starring Shirley Jones and featuring David Cassidy . Jones played a widowed mother , and Cassidy played the oldest of her five
children who embarked on a music career .
</item 9>

<item 10>
The Partridge Family
at 02 : 06 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
The Partridge Family
wikipedia.org/w/index.php?title=The_Partridge_Family&oldid=837155910 '' Categories : The Partridge Family 1970 American television series debuts 1974 American
television series endings 1970s American sitcoms American Broadcasting Company network shows American television sitcoms Bell Records artists English - language
television programs Fictional families Fictional musical groups Musical television series Television series based on singers and musicians Television series by
Sony Pictures Television Television shows set in California Television series about families Television programs adapted into comics Hidden categories : Use mdy
dates from October 2012 Articles needing additional references from May 2016 All articles needing additional references Articles containing potentially dated
statements from January 2011 All articles containing potentially dated statements Wikipedia articles with MusicBrainz identifiers Talk Contents About Wikipedia
Wikiquote Deutsch Español فارسی Français Italiano Nederlands 日本 語 Norsk nynorsk Português Русский Simple English Srpskohrvatski / српскохрватски Svenska 4 more
Edit links This page was last edited on 19 April 2018 , at 02 : 06 .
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
The Partridge Family
Tatum claimed that she had submitted a similar premise to Screen Gems prior to 1970 called Baker 's Half - Dozen . The matter was resolved out of court , with
Tatum receiving a reported $150,000 from Screen Gems . The Partridge Family , season 1 Cast and characters ( edit ) Shirley Jones as Shirley Partridge : vocals
, keyboard , tambourine , percussion David Cassidy as Keith Partridge : lead vocals , rhythm guitar , electric lead guitar , banjo Susan Dey as Laurie Partridge
: vocals , harmony , piano , Hammond organ , percussion Danny Bonaduce as Danny Partridge : vocals , bass guitar Jeremy Gelbwaks as Chris Partridge ( season 1 )
: vocals , drums Brian Forster as Chris Partridge ( seasons 2 -- 4 ) : vocals , drums Suzanne Crough as Tracy Partridge : tambourine , percussion Dave Madden as
Reuben Kincaid : band manager Ricky Segall as Ricky Stevens ( season 4 ) : singer Simone , the family 's pet dog ( season 1 only ) On the show 's soundtrack and
records , none of the actors actually played the indicated instruments , and only Jones and primarily Cassidy sang .
</item 13>

<item 14>
The Partridge Family
In fall 2010 , Cassidy dared Bonaduce to learn how to play the bass guitar lines on the songs the Partridge Family performed . Bonaduce learned the bass guitar
line for `` Does n't Somebody Want to Be Wanted '' , stating that although he had no ability to read music , the song was relatively easy to learn ; Cassidy and
Bonaduce subsequently performed together on rare occasions . Animated spin - off ( edit ) The Partridges had a brief resurgence in animated form which saw the
family propelled into the future . The animated Partridges first appeared when the kids did a series of guest spots on Goober and the Ghost Chasers . That idea
evolved into a CBS Saturday morning Hanna - Barbera - produced cartoon in 1974 , Partridge Family 2200 A.D. ( also called The Partridge Family in Outer Space
when rerun later as part of Fred Flintstone and Friends ) . Shirley Jones and David Cassidy did not voice their animated and Susan Dey and Dave Madden had very
limited involvement with this cartoon .
</item 14>

<item 15>
The Partridge Family
True Hollywood Story , Biography and VH1 's Behind the Music . When the digital subchannel Antenna TV premiered in January 2011 , The Partridge Family became
one of its offerings through the network 's distribution agreement with Sony Pictures Television ( parent company and successor of series producer Screen Gems )
. Reception ( edit ) Awards and nominations ( edit ) Year Association Result 1971 Grammy Awards Best New Artist Nominated Golden Globe Awards Best TV Show --
Musical / Comedy Nominated 1972 Best TV Show -- Musical / Comedy Nominated 2003 TV Land Awards Quintessential Non-Traditional Family Nominated Hippest Fashion
Plate -- Male to David Cassidy Won Favorite Teen Dream -- Female to Susan Dey Won Irreplaceable Replacement for Brian Forster replacing Jeremy Gelbwaks
Nominated 2006 Favorite Singing Siblings Nominated The Most Irreplaceable Replacement for Brian Forster replacing Jeremy Gelbwaks Nominated 2007 Most Beautiful
Braces -- Susan Dey Nominated Media ( edit ) Discography ( edit ) Main article : The Partridge Family discography The Partridge Family was produced for ABC by
Screen Gems .
</item 15>

<item 16>
The Partridge Family
The company promoted the show by releasing a series of albums featuring the family band , though David Cassidy and Shirley Jones , who sang background , were
the only cast members who were actually featured on the recordings . As the show and other associated merchandising soared , David Cassidy became a teen idol .
The producers signed Cassidy as a solo act as well . Cassidy began touring with his own group of musicians , performing Partridge songs as well as hits from his
own albums , to thousands of screaming teenagers in major stadiums across the USA , UK , Europe , Japan and Australia . The Partridge Family 's biggest hit came
in 1970 with the song `` I Think I Love You '' , written by Tony Romeo ( who had previously written several of the Cowsills ' hits ) , peaked at Number 1 on the
Billboard charts in December of that year . It sold over five million copies , outselling the Beatles ' `` Let It Be '' , was awarded a gold disc , and made the
group the third fictional artist to have a No. 1 hit ( after The Chipmunks and The Archies ) .
</item 16>

<item 17>
The Partridge Family
Somethin ' always happens whenever we 're together We get a happy feelin ' when we 're singing a song ... '' ( from `` C'Mon Get Happy '' ) Broadcast History (
edit ) For its final season , ABC moved the show from its 8 : 30 pm Friday night slot ( where it rated first in its timeslot ) to Saturday at 8 : 00 pm (
opposite CBS ' top - rated All in the Family , with which it could not compete successfully ) . After the show 's popularity began to decline in the US , it
began to increase in the UK . This new popularity in the UK gave them five UK Top 20 Hits , some of which were less popular in the States . After 96 episodes
and eight Partridge Family albums , ABC canceled the show . Ratings ( edit ) ( Households with TV : 62,100,000 ) 1970 -- 1971 : No. 26 The Partridge Family ABC
Estimated Audience 11,899,800 1971 -- 1972 : No. 16 The Partridge Family ABC Estimated Audience 14,034,600 1972 -- 1973 : No.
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
Board game ( edit ) Released in 1971 by Milton Bradley , The Partridge Family Game offers a glimpse of what life on the road was like for one of TV 's favorite
fictional pop bands . The back of the box explains , `` As on TV , many happenings occur to the Partridge family , this game describes one of them . They have
finished playing at a local arena and must hurry to their BUS to get traveling again . On the way , they may have some delays . '' The object of the game is to
be the first player to get back to the tour bus . Comic books ( edit ) Charlton Comics produced a comic book featuring The Partridge Family between March 1971
and December 1973 . It features stories about the characters , song lyrics and features about David Cassidy . The drawings were provided by Don Sherwood .
Reunion special ( edit ) Three years after the show 's cancellation , Shirley Jones and other cast members gathered with cast members of My Three Sons for the
ABC special Thanksgiving Reunion with The Partridge Family and My Three Sons , that aired on November 25 , 1977 .
</item 19>

<item 20>
The Partridge Family
( hide ) The Partridge Family David Cassidy Shirley Jones Danny Bonaduce Susan Dey Jeremy Gelbwaks Brian Forster Suzanne Crough Dave Madden Studio albums The
Partridge Family Album Up to Date Sound Magazine A Partridge Family Christmas Card Shopping Bag The Partridge Family Notebook Crossword Puzzle Bulletin Board
Other albums At Home with Their Greatest Hits The World of the Partridge Family Greatest Hits The Definitive Collection Come On Get Happy ! : The Very Best of
The Partridge Family Singles `` I Think I Love You '' `` Does n't Somebody Want to Be Wanted '' `` I 'll Meet You Halfway '' `` I Woke Up in Love This Morning
'' `` It 's One of Those Nights ( Yes Love ) '' `` Breaking Up Is Hard to Do '' `` Looking Through the Eyes of Love '' Related articles List of The Partridge
Family episodes The Partridge Family discography David Cassidy discography Wes Farrell Goober and the Ghost Chasers Partridge Family 2200 A.D. MusicBrainz :
3376b487 - 95b4 - 42e6 - b7f4 - 71cffffcad97 Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=1acf423f8e020704 ===

=== ITEM id=3dc8129fe39f4f15 ===
Gold sentences and facts:
Sentence 0: Cousins Bo ( Seann William Scott ) , Luke ( Johnny Knoxville ) , and Daisy Duke ( Jessica Simpson ) run a moonshine business for their Uncle Jesse ( Willie Nelson ) in Hazzard County , Georgia . The cousins ' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the `` General Lee '' . Along the way , the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg , widely known as `` Boss Hogg '' ( Burt Reynolds ) , and his willing but dimwitted henchman , Sheriff Rosco P. Coltrane ( M.C. Gainey ) .
  Fact 0.0: Bo, played by Seann William Scott, is a cousin
  Fact 0.1: Luke, played by Johnny Knoxville, is a cousin
  Fact 0.2: Daisy Duke, played by Jessica Simpson, is a cousin
  Fact 0.3: Bo, Luke, and Daisy Duke run a moonshine business
  Fact 0.4: Bo, Luke, and Daisy Duke run the moonshine business for their Uncle Jesse
  Fact 0.5: Uncle Jesse, played by Willie Nelson, is their uncle
  Fact 0.6: The moonshine business is in Hazzard County, Georgia
  Fact 0.7: The cousins' primary mode of transportation is an orange 1969 Dodge Charger
  Fact 0.8: The boys affectionately refer to the orange 1969 Dodge Charger as the 'General Lee'
  Fact 0.9: The family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg
  Fact 0.10: Jefferson Davis Hogg is widely known as 'Boss Hogg'
  Fact 0.11: Boss Hogg is played by Burt Reynolds
  Fact 0.12: Boss Hogg has a willing but dimwitted henchman, Sheriff Rosco P. Coltrane
  Fact 0.13: Sheriff Rosco P. Coltrane is played by M.C. Gainey
  Fact 0.14: Sheriff Rosco P. Coltrane is willing but dimwitted
Sentence 1: Jessica Simpson as Daisy Duke
  Fact 1.0: Jessica Simpson plays Daisy Duke

Retrieved items:
<item 1>
The Dukes of Hazzard (film)
Pictures . As in the television series , the film depicts the adventures of cousins Bo , Luke , and Daisy , and their Uncle Jesse , as they outfox crooked
Hazzard County Commissioner Boss Hogg and Sheriff Rosco P. Coltrane . The film was the acting debut of pop singer Jessica Simpson . While financially successful
, the film met with negative reviews from critics . The film was followed by a direct - to - video prequel titled The Dukes of Hazzard : The Beginning ( 2007 )
. Contents ( hide ) 1 Plot 2 Cast 2.1 Cameos 3 Production 3.1 Stunts 3.2 Locations 4 Reception 4.1 Box office 4.2 Critical reception 4.3 Awards 5 Controversy 6
Soundtrack 7 Unrated Cut 8 Prequel 9 References 10 External links Plot ( edit ) Cousins Bo ( Seann William Scott ) , Luke ( Johnny Knoxville ) , and Daisy Duke
( Jessica Simpson ) run a moonshine business for their Uncle Jesse ( Willie Nelson ) in Hazzard County , Georgia .
</item 1>

<item 2>
The Dukes of Hazzard (film)
( 1997 ) The Dukes of Hazzard : Hazzard in Hollywood ( 2000 ) Remake films The Dukes of Hazzard ( 2005 ) The Dukes of Hazzard : The Beginning ( 2007 ) Video
games The Dukes of Hazzard Racing for Home Daisy Dukes It Out Return of the General Lee Spin - offs Enos The Dukes See also The General Lee Boar 's Nest Jerry
Rushing `` Theme from The Dukes of Hazzard ( Good Ol ' Boys ) '' Moonrunners Hazard Run Films directed by Jay Chandrasekhar Puddle Cruiser ( 1996 ) Super
Troopers ( 2001 ) Club Dread ( 2004 ) The Dukes of Hazzard ( 2005 ) Beerfest ( 2006 ) Broken Lizard Stands Up ( 2010 ) The Babymakers ( 2012 ) Super Troopers 2
( 2018 ) VIAF : 185752175 LCCN : no2005089888 Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
The Dukes of Hazzard (film)
Pauline informs the Dukes that Rosco seized another farm on charges , so Bo and Luke investigate a local construction site and find geologic core samples with
the help of bait - shop owner Sheev ( Kevin Heffernan ) . Meanwhile , Coltrane makes arrangements to seize the General Lee as `` evidence '' from the local auto
body shop run by the Dukes ' friend Cooter Davenport ( David Koechner ) , who instead turns the car into a hot rod and applies a new paint job and horn , in
return for finally getting payment for all the work he has done ( `` ... ' cause that 's how this works ... '' ) for the boys in the past . Sheriff 's car at
location in Thousand Oaks , California After retrieving the General Lee before Rosco can , the Dukes go to Atlanta to visit a local university geology lab ,
meeting with Katie - Lynn Johnson ( Nikki Griffin ) , a Hazzard county girl and the Dukes ' love interest , and her Australian roommate Annette ( Jacqui Maxwell
) . At the lab , they discover Boss Hogg 's intentions of turning the county into a strip coal mine .
</item 3>

<item 4>
The Dukes of Hazzard (film)
Gainey as Sheriff Rosco P. Coltrane Michael Weston as Deputy Enos Strate Lynda Carter as Pauline James Roday as Billy Prickett Kevin Heffernan as Derek `` Sheev
'' Sheevington Nikki Griffin as Katie - Lynn Johnson Jacqui Maxwell as Annette Alice Greczyn as Laurie Pullman Junior Brown as The Balladeer ( narrator ) Joe
Don Baker as Governor Jim Applewhite Barry Corbin as Bill Pullman Andrew Prine as Angry Man Randy Orton as Bo Duke ( Stunt double ) Cameos ( edit ) All five
members of the comedy film troupe Broken Lizard make appearances in the film , classified as cameos , except for Kevin Heffernan , who had a larger speaking
role ( Sheev ) . Broken Lizard cameos Steve Lemme appears as Jimmy Pullman , the son of Bill Pullman , in an early car chase scene in which he accidentally
shoots the inside of his father 's truck . Jay Chandrasekhar and Erik Stolhanske reprise their roles as Ramathorn and Rabbit from the Broken Lizard comedy ,
Super Troopers .
</item 4>

<item 5>
The Dukes of Hazzard (film)
wikipedia.org/w/index.php?title=The_Dukes_of_Hazzard_(film)&oldid=838270535 '' Categories : 2005 films English - language films The Dukes of Hazzard films 2000s
buddy films 2000s comedy films 2000s adventure comedy films 2000s road movies American adventure comedy films American action comedy films American buddy films
American road movies Auto racing films Buddy comedy films Films about cousins Films about fraternities and sororities Films based on adaptations Films based on
television series Films directed by Jay Chandrasekhar Films set in Georgia ( U.S.
</item 5>

<item 6>
The Dukes of Hazzard (film)
The Dukes of Hazzard ( film ) - wikipedia The Dukes of Hazzard ( film ) Jump to : navigation , search The Dukes of Hazzard Theatrical release poster Directed by
Jay Chandrasekhar Produced by Bill Gerber Screenplay by John O'Brien Story by John O'Brien Jonathan L. Davis Based on Characters by Gy Waldron Starring Johnny
Knoxville Seann William Scott Jessica Simpson Burt Reynolds Willie Nelson Narrated by Junior Brown Music by Nathan Barr Cinematography Lawrence Sher Edited by
Lee Haxall Myron I. Kerstein Production company Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date August 5 , 2005 ( 2005 - 08 - 05 )
Running time 104 minutes Country United States Language English Budget $50 million Box office $111.1 million The Dukes of Hazzard is a 2005 American buddy
comedy road film based on the television series , The Dukes of Hazzard . The film was directed by Jay Chandrasekhar and released on August 5 , 2005 , by Warner
Bros. Pictures .
</item 6>

<item 7>
The Dukes of Hazzard (film)
In a film review , a New York Daily News entertainment columnist said the movie 's sex humor is `` cruder '' than the TV series , but that it is `` nearly
identical to the TV series in ... its ogling of the posterior of cousin Daisy Duke . '' Although initially he commented that he enjoyed the new style of
relationship between the movie versions of Bo and Luke , John Schneider , who played Bo Duke in the original series , was later asked if he saw the film and
said : `` My gosh ... it was terrible ! It was n't Dukes . It was true to whatever it was ; I just do n't know what that was ! '' Soundtrack ( edit ) Main
article : These Boots Are Made for Walkin ' § Jessica Simpson version Jessica Simpson recorded her own version of `` These Boots Are Made for Walkin ' '' ( and
added her own lyrics ) for the soundtrack to the film The Dukes of Hazzard ( 2005 ) . Performed from the point of view of her character in the movie , Simpson
's cover was co-produced by Jimmy Jam and Terry Lewis , and was released as the soundtrack 's first single in 2005 .
</item 7>

<item 8>
The Dukes of Hazzard (film)
The characters are now campus security officers , who give a warning to the Duke boys for driving too slowly . Paul Soter appears as TV newsman Rick Shakely ,
who is reporting from the Hazzard Road Rally . Charlie Finn , who played a dimwitted fast - food employee in Super Troopers , appears as a dimwitted geology
student who assists the Duke boys with the coal samples . Other notable cameos During the bar - fight scene , Indy - car driver A.J. Foyt IV appears as himself
. Bloopers roll under the ending credits , one of which features Rip Taylor interrupting the bedroom scene with Luke and the two college girls . Taylor had
previously appeared with Knoxville in Jackass : The Movie . Production ( edit ) Stunts ( edit ) Knoxville said he was initially reluctant to take on the role ,
but was persuaded by script changes and the presence of Dan Bradley as stunt coordinator and second unit for the car chase scenes . Knoxville praised him ,
saying , `` everyone in Hollywood wants Dan Bradley to shoot their car stuff '' . Locations ( edit ) The majority of the film was shot in and around Clinton ,
Louisiana .
</item 8>

<item 9>
The Dukes of Hazzard (film)
Controversy ( edit ) Before the release of this film , Warner Bros. reportedly paid $17.5 million to the producer of Moonrunners , the movie that inspired the
television series . This was soon followed by a claim from screenwriter Gy Waldron . The Hollywood Reporter reported that James Best , who portrayed Rosco P.
Coltrane in the original series , filed suit in late July 2011 over royalties he was contracted to receive over spinoffs that `` used his identity '' . Ben
Jones , who played Cooter Davenport in the original series , criticized the film for its emphasis on sexual content , suggesting that the original series was
more family - oriented and not as sexualized . He called for fans of the television series to boycott the film `` unless they clean it up before the August 5th
release date . '' Some have countered that the original series also contained sexual themes , primarily Catherine Bach 's ( Daisy Duke ) much - displayed ``
short shorts '' ( which have become so ubiquitous in American culture that skimpy blue jean cutoff shorts are now often simply called `` Daisy Dukes '' ) .
</item 9>

<item 10>
The Dukes of Hazzard (film)
References ( edit ) Jump up ^ `` Johnny Knoxville interview for Dukes Of Hazzard '' . Web.archive.org. 2007 - 12 - 28 . Archived from the original on December
28 , 2007 . Retrieved 2012 - 03 - 20 . Jump up ^ `` Top August Opening Weekends at the Box Office '' . Boxofficemojo.com . Retrieved 2012 - 03 - 20 . Jump up ^
Roger Ebert Reviews The Dukes of Hazzard Jump up ^ `` Ebert and Roeper 's Worst of 2005 '' . Rope Of Silicon.com . Jump up ^ `` Dukes of Hazzard , The ( 2005 )
: Reviews '' . Metacritic . Retrieved 2012 - 03 - 20 . Jump up ^ `` Archived copy '' . Archived from the original on 2013 - 01 - 25 . Retrieved 2012 - 05 - 02 .
Jump up ^ `` ' Dukes of Hazzard ' Sheriff Sues Warner Bros.
</item 10>

<item 11>
The Dukes of Hazzard (film)
It became Simpson 's fifth top - 20 single in the United States and its music video drew some controversy because of its sexual imagery . Both the original Ram
Jam version of `` Black Betty '' , and the Sylvia Massy produced remake by Spiderbait appear in the film . `` If You Want Blood ( You 've Got It ) '' and ``
Shoot to Thrill '' are played by AC / DC . Unrated cut ( edit ) In 2008 , an unrated cut restored changes made to get a PG - 13 rating from the Motion Picture
Association of America . The unrated cut was released on DVD , and included rated and unrated bonus features , including unrated deleted scenes and blooper
scenes . This edition was not rated by the MPAA , but would have unquestionably been rated R for nudity , language , and violent driving stunts . Prequel ( edit
) A prequel to the film , titled The Dukes of Hazzard : The Beginning , was released to television on March 4 , 2007 , and released to DVD on March 13 , 2007 .
</item 11>

<item 12>
The Dukes of Hazzard (film)
The cousins ' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the `` General Lee '' . Along the way ,
the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg , widely known as `` Boss Hogg '' ( Burt Reynolds ) , and his willing but
dimwitted henchman , Sheriff Rosco P. Coltrane ( M.C. Gainey ) . After Rosco has the General Lee impounded after Bo and Luke 's attempt to run away from a
daughter of one their many moonshine customers , Billy Prickett ( James Roday ) , a famous stock - car driver , enters Hazzard to participate in the rally .
Meanwhile , Rosco plants a fake moonshine still ( `` ' cause he 's too dumb to find the real one '' ) in Uncle Jesse 's barn and seizes the Duke property in the
interest of eminent domain for Boss Hogg , forcing the family to temporarily reside with neighbor and Uncle Jesse 's love - interest , Pauline ( Lynda Carter )
.
</item 12>

<item 13>
The Dukes of Hazzard (film)
According to review aggregator Rotten Tomatoes , 14 % of critics gave the film positive reviews , based on 168 reviews ; the website 's consensus called the
film `` A dumb , goofy , and vacuous adaptation of a TV show where plot is simply an excuse to string together the car chases . '' The film received an average
rating of 33 % on Metacritic based on 36 reviews , indicating `` Generally unfavorable reviews . '' Longtime fans of the original Dukes of Hazzard series were
generally disappointed by the film . Awards ( edit ) At the 26th Golden Raspberry Awards , the film received seven nominations , but did not win any .
</item 13>

<item 14>
The Dukes of Hazzard (film)
The final scene shows a cook - out at the Dukes ' house where Pauline convinces Uncle Jesse , who could not be found because he was `` using the meat smoker ''
, to get up and play the television series ' main theme . Bo and Luke are romantically involved with the girls in the General Lee when they are caught by Luke
's other love - interest Laurie Pullman ( Alice Greczyn ) from the introduction of the film , who proceeds to chase them with a shotgun as they drive away .
During the credits , outtakes from the production of the film are shown . Cast ( edit ) Knoxville and Scott at the premiere Johnny Knoxville as Luke Duke Seann
William Scott as Bo Duke Jessica Simpson as Daisy Duke Burt Reynolds as Boss Hogg Willie Nelson as Uncle Jesse Duke David Koechner as Cooter Davenport M.C.
</item 14>

<item 15>
The Dukes of Hazzard (film)
The two race to the farmhouse to cause a distraction to the waiting Hazzard County sheriff 's deputies and Georgia state troopers , while Daisy and Cooter
rescue Jesse and Pauline . Meanwhile , the college girls head to the rally with Sheev to inform the townsfolk about the vote on the strip - mining ordinance .
Because of Sheev 's armadillo hat and lack of pants , no one listens , so Bo leaves for the rally while Luke and Jesse team up to foil the county and state
police who are chasing Bo , interfering with the race . Upon crossing the finish line first , before Billy , the two continue racing back and forth all the way
into town , leading the townsfolk to the courthouse just in time to vote against Boss Hogg 's proposed ordinance . At the courthouse , Daisy takes advantage of
the governor of Georgia 's presence and TV cameras to convince him to pardoning the boys , so Uncle Jesse takes the opportunity to knock out Boss Hogg and gets
a pardon for assaulting a county commissioner at the same time .
</item 15>

<item 16>
The Dukes of Hazzard (film)
Locations ( edit ) The majority of the film was shot in and around Clinton , Louisiana . The street scenes are set in Atlanta , but filmed in the New Orleans
Central Business District , and the university scenes were shot on the campus of Louisiana State University . Reception ( edit ) Box office ( edit ) The film
was number one at the box office its opening weekend and grossed $30.7 million on 3,785 screens . It also had an adjusted - dollar rank of number 24 all - time
for August releases . The film eventually collected $111 million worldwide , although it was much less successful financially outside the United States .
Critical reception ( edit ) Roger Ebert gave the film one star , calling it a `` lame - brained , outdated wheeze '' and wondered that Burt Reynolds ' part in
the film is `` karma-wise ... the second half of what Smokey and the Bandit was the first half of '' . Ebert also named it the second - worst film of the year
and Richard Roeper named it the worst film of 2005 .
</item 16>

<item 17>
The Dukes of Hazzard (film)
www.usatoday.com . January 5 , 2006 . Retrieved 2008 - 07 - 31 . Jump up ^ Wurm , Gerald . `` Dukes of Hazzard , The ( Comparison : Theatrical Cut - Unrated
Edition ) - Movie-Censorship.com '' . www.movie-censorship.com . External links ( edit ) Wikimedia Commons has media related to The Dukes of Hazzard ( film ) .
Wikiquote has quotations related to : The_Dukes_of_Hazzard_ ( film ) The Dukes of Hazzard on IMDb The Dukes of Hazzard at AllMovie The Dukes of Hazzard at Box
Office Mojo The Dukes of Hazzard at Rotten Tomatoes The Dukes of Hazzard at HazzardNet.com The Dukes of Hazzard Episodes Characters Bo Duke Luke Duke Daisy Duke
Sheriff Rosco P. Coltrane Boss Hogg Television films The Dukes of Hazzard : Reunion !
</item 17>

<item 18>
The Dukes of Hazzard (film)
Jump up ^ `` ' Dukes of Hazzard ' Sheriff Sues Warner Bros. for Millions in Royalties '' . The Hollywood Reporter. 2011 - 08 - 02 . Retrieved 2011 - 12 - 04 .
Jump up ^ Dukes of Hazzard , Cooter 's Place , archived from the original on 2005 - 07 - 16 Jump up ^ NY Daily News , New York , August 5 , 2005 , archived from
the original on 2005 - 10 - 30 , retrieved September 2009 Check date values in : access - date = ( help ) Jump up ^ Exclusive Interview : John Schneider ,
Moviehole , 2007 - 12 - 28 , archived from the original on 2007 - 12 - 28 Jump up ^ `` Jessica Simpson : Singles Chart History '' . billboard.com . Retrieved
2008 - 08 - 07 . Jump up ^ `` USATODAY.com - Jessica Simpson kicks off People 's Choice Awards '' . www.usatoday.com . January 5 , 2006 .
</item 18>

<item 19>
The Dukes of Hazzard (film)
They are later arrested by Atlanta Police after running from campus police . Back in Hazzard , Daisy learns , with the help of Sheriff 's Deputy Enos Strate (
Michael Weston ) , that Billy Prickett has been hired by Boss Hogg to participate in the rally as a ringer . Boss Hogg then heads to Atlanta , where he informs
the Duke boys , in lock - up , that they are too late to stop him and reveals that the vote on Hogg 's proposition is at the same time as the rally , explaining
Billy Prickett 's involvement . During a transfer from detainment , Daisy helps the boys escape from the patrol car , and they speed home to try to inform the
townsfolk , escaping Atlanta Police , and the Georgia State Patrol after Bo outmaneuvers the city cops . Upon returning home , the Dukes discover that Boss Hogg
and Rosco had taken Uncle Jesse and Pauline hostage , an obvious trap for the boys , and that Billy is in on the scheme because he is ashamed of the town 's low
status .
</item 19>

<item 20>
The Dukes of Hazzard (film)
Worst Picture - lost to Dirty Love Worst Director ( Jay Chandrasekhar ) - lost to John Mallory Asher for Dirty Love Worst Screenplay ( John O'Brien ) - lost to
Jenny McCarthy for Dirty Love Worst Supporting Actor ( Burt Reynolds ) - lost to Hayden Christensen in Star Wars : Episode III -- Revenge of the Sith Worst
Supporting Actress ( Jessica Simpson ) - lost to Paris Hilton in House of Wax Worst Screen Couple ( Jessica Simpson and her Daisy Dukes ) - lost to Nicole
Kidman and Will Ferrell in Bewitched Worst Remake or Sequel - lost to Son of the Mask At the People 's Choice Awards , Simpson won the `` Favorite Song from a
Movie '' award for her cover of Nancy Sinatra 's `` These Boots Are Made For Walkin ' '' . The film was nominated for two MTV Movie Awards , including Best On -
Screen Team ( Johnny Knoxville , Seann William Scott , and Jessica Simpson ) , and Sexiest Performance ( Jessica Simpson ) . Simpson won the Choice Breakout
Female award for her role in the film at the Teen Choice Awards . Controversy ( edit ) Before the release of this film , Warner Bros.
</item 20>
=== END ITEM id=3dc8129fe39f4f15 ===

=== ITEM id=6773a266588c5a9e ===
Gold sentences and facts:
Sentence 0:  It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip Island.
  Fact 0.0: The area covers 1,383 sqkm.
  Fact 0.1: The area is south east of Melbourne.
  Fact 0.2: The area stretches from outer suburban Pakenham through rural areas.
  Fact 0.3: The area stretches to the coast at Inverloch and Phillip Island.
Sentence 1:  It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi, and part of suburban Pakenham.
  Fact 1.0: The area includes the town of Bass.
  Fact 1.1: The area includes the town of Cape Patterson.
  Fact 1.2: The area includes the town of Corinella.
  Fact 1.3: The area includes the town of Cowes.
  Fact 1.4: The area includes the town of Grantville.
  Fact 1.5: The area includes the town of Inverloch.
  Fact 1.6: The area includes the town of Kilcunda.
  Fact 1.7: The area includes the town of Koo Wee Rup.
  Fact 1.8: The area includes the town of Lang Lang.
  Fact 1.9: The area includes the town of Rhyll.
  Fact 1.10: The area includes the town of San Remo.
  Fact 1.11: The area includes the town of Ventnor.
  Fact 1.12: The area includes the town of Wonthaggi.
  Fact 1.13: The area includes part of suburban Pakenham.
Sentence 2: Pakenham is a satellite suburb of Melbourne on the edge of the West Gippsland region of Victoria, Australia, 56 km south-east of Melbourne's Central Business District, located within the Shire of Cardinia local government area.
  Fact 2.0: Pakenham is a satellite suburb of Melbourne.
  Fact 2.1: Pakenham is on the edge of the West Gippsland region of Victoria, Australia.
  Fact 2.2: Pakenham is 56 km south-east of Melbourne's Central Business District.
  Fact 2.3: Pakenham is located within the Shire of Cardinia local government area.

Retrieved items:
<item 1>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 1>

<item 2>
Beaconsfield, Victoria
Beaconsfield is a satellite suburb of Melbourne, Victoria, Australia, 46 km south-east of Melbourne's Central Business District, located within the Shire of
Cardinia local government area.

 Beaconsfield recorded a population of 6,714 at the 2016 Census.
</item 2>

<item 3>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 3>

<item 4>
Electoral district of North Eastern Boroughs
North Eastern Boroughs was an electoral district of the Legislative Assembly in the Australian state of New South Wales from 1856 to 1859 that included the
towns of Newcastle, Stockton and Raymond Terrace.

 It was partly replaced by the electoral district of Newcastle and the electoral district of Hunter.
</item 4>

<item 5>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 5>

<item 6>
Electoral district of Braidwood
Braidwood was an electoral district of the Legislative Assembly in the Australian state of New South Wales between 1859 and 1904, which included the town of
Braidwood.

 It replaced parts of the electoral district of United Counties of Murray and St Vincent and the electoral district of Southern Boroughs.

 In 1904 it was largely absorbed into the electoral district of Queanbeyan.
</item 6>

<item 7>
Barry Way
The Barry Way is a partly unsealed alpine road running from Jindabyne southwest to the Victorian border, where it becomes the Snowy River Road.

 It eventually leads to Buchan, a total distance of 170 kilometres with no services or towns.

 It is sealed for the first 27 kilometres from Jindabyne, becoming unsealed at Ingebirah Gap, remaining so as far as the Victorian border.

 The road passes through some very remote and unspoilt wilderness in the Australian Alps.

 The scenery along the road provides views of the Snowy River valley and the surrounding mountains.

 There are a number of campsites along the road, from Jacobs River southwards.

 During the summer months, the weather on the Barry Way can be extremely hot and the sun's rays powerful whilst in winter the road can be closed for
considerable amounts of time due to heavy snowfalls and dangerous ice.

 At the NSW/VIC border, the Barry Way becomes known as Snowy River Road and continues southward into the Gippsland region of Victoria.
</item 7>

<item 8>
RAAF Base Amberley
RAAF Base Amberley (ICAO: YAMB) is a Royal Australian Air Force (RAAF) military airbase located 8 km southwest of Ipswich, Queensland in Australia and 50 km
southwest of Brisbane.

 It is currently home to No. 1 Squadron and No. 6 Squadron (operating the F/A-18F Super Hornet), No. 33 Squadron (taking delivery of the Airbus KC-30A) and No.
36 Squadron (operating the Boeing C-17 Globemaster III jet transport).

 Amberley is also home to Army units making up the 9th Force Support Battalion (9FSB).

 Located on 1600 ha , RAAF Amberley is the largest operational base in the RAAF, employing over 5,000 uniformed and civilian personnel.

 There are a variety of other formations on the base such as training colleges and maintenance areas.

 Amberley's largest squadron in terms of personnel is No. 382 Expeditionary Combat Support Squadron RAAF (ECSS) providing both garrison and deployed combat
support.
</item 8>

<item 9>
Alpine National Park (Victoria): 646,000 ha, Australia’s largest; includes Mount Bogong (1,986 m), borders Kosciuszko NP, and joined the Australian National
Heritage List in 2008. Tweed Volcano: 23-million-year-old NSW shield volcano; erosion formed the Southern Hemisphere’s largest caldera. Barry Way: remote 170-km
alpine route from Jindabyne to Buchan, partly unsealed and seasonally hazardous. Broken Hill
</item 9>

<item 10>
John Hatton (politician)
John Edward Hatton AO (born 29 May 1933) is former Australian politician, and a National Trust of Australia nominated Australian Living Treasure.

 He was the independent member of the Legislative Assembly of the New South Wales parliament for the seat of South Coast from 1973 to 1995.

 Notably, the allegations about police corruption Hatton raised in Parliament resulted in the Wood Royal Commission.

 He is currently a social activist in his local community.
</item 10>

<item 11>
Low Transit Industries
Low Transit Industries was an independent record label founded in Melbourne, Australia in 1999 by Darren Smallman (BATTLE WORLDWIDE) and Simon Baird.

 The label toured and released bands across the world until 2010 when the partners closed operations due to Darren Smallman moving to the UK where he now runs
BATTLE WORLDWIDE which is a record label, book publisher, music publisher and PR services company.
</item 11>

<item 12>
Pakenham, Victoria
Pakenham is a satellite suburb of Melbourne on the edge of the West Gippsland region of Victoria, Australia, 56 km south-east of Melbourne's Central Business
District, located within the Shire of Cardinia local government area.

 Pakenham recorded a population of 46,421 at the 2016 Census.
</item 12>

<item 13>
Spencer Park, Queensland
Spencer Park (currently known as Corporate Travel Management Stadium) is a football stadium located in the suburb of Newmarket, north of Brisbane, Queensland,
Australia.

 It is home to National Premier Leagues Queensland team Brisbane City FC.

 The stadium, while officially holding 10,000, seats only 3,000 under the grandstand, the "Gino Merlo Stand".

 The stadium opened in 1963 on the site of an old Brisbane City Council waste disposal site, and underwent a major renovation in 1981 with the construction of
the Gino Merlo Stand.

 The stadium is home to La Rustica restaurant, where traditional Italian foods, including pizza, are served.
</item 13>

<item 14>
Electoral district of Nunawading
The electoral district of Nunawading was an electoral district of the Legislative Assembly in the Australian state of Victoria, located in the eastern Melbourne
suburb of Nunawading.

 A notable former member was future Prime Minister, Robert Menzies.
</item 14>

<item 15>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 15>

<item 16>
Officer, Victoria
Officer is a satellite suburb of Melbourne, Victoria, Australia, 54 km south-east of Melbourne's Central Business District, located within the Shire of Cardinia
local government area.

 Officer recorded a population of 7,133 at the 2016 Census.
</item 16>

<item 17>
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 17>

<item 18>
Electoral district of Broken Hill
Broken Hill was an electoral district of the Legislative Assembly in the Australian state of New South Wales.

 From 1894 to 1913, the Broken Hill district was covered by the electoral districts of "Broken Hill", Willyama and Sturt.

 In the 1912 redistribution, the electoral district of "Broken Hill" was abolished and absorbed into "Willyama" and "Sturt".

 In 1920, "Willyama", "Sturt" and the electoral district of Cobar were combined to create a three-member "Sturt".

 In 1927, single-member electorates were recreated and the city of Broken Hill was split between "Sturt" and Murray.

 From 1932, the city of Broken Hill was split between "Sturt" and Cobar.

 In 1968 "Sturt" was renamed Broken Hill and included all of the city of Broken Hill.

 In 1999, it was merged with part of "Murray" and renamed the electoral district of Murray-Darling.
</item 18>

<item 19>
Electoral district of Emerald Hill
Emerald Hill was an electoral district of the Victorian Legislative Assembly, Australia.

 It covered part of the inner-city suburb South Melbourne and consisted part of the previous Electoral district of South Melbourne which was abolished in 1859.

 (The other part of the South Melbourne electorate became the Electoral district of Sandridge).
</item 19>

<item 20>
Electoral district of Tullamarine
Electoral district of Tullamarine was an electoral district of the Legislative Assembly in the Australian state of Victoria.

 The district centred on the suburb of Tullamarine, about 17km north-west of Melbourne.
</item 20>
=== END ITEM id=6773a266588c5a9e ===

=== ITEM id=8cfaeb255aee7dda ===
Gold sentences and facts:
Sentence 0: Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant", his ten-novel fantasy series.
  Fact 0.0: Stephen Reeder Donaldson was born on May 13, 1947.
  Fact 0.1: Stephen Reeder Donaldson is an American novelist.
  Fact 0.2: Stephen Reeder Donaldson writes fantasy novels.
  Fact 0.3: Stephen Reeder Donaldson writes science fiction novels.
  Fact 0.4: Stephen Reeder Donaldson writes mystery novels.
  Fact 0.5: Stephen Reeder Donaldson is most famous for "The Chronicles of Thomas Covenant".
  Fact 0.6: "The Chronicles of Thomas Covenant" is a ten-novel fantasy series.
  Fact 0.7: "The Chronicles of Thomas Covenant" is a series by Stephen Reeder Donaldson.
Sentence 1: Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.
  Fact 1.0: Michael John Moorcock was born on 18 December 1939.
  Fact 1.1: Michael John Moorcock is an English writer.
  Fact 1.2: Michael John Moorcock is primarily a writer of science fiction.
  Fact 1.3: Michael John Moorcock is primarily a writer of fantasy.
  Fact 1.4: Michael John Moorcock has also published literary novels.

Retrieved items:
<item 1>
A Cure for Cancer
A Cure for Cancer is a novel by British fantasy and science fiction writer Michael Moorcock, first published in London 1971 by Allison and Busby.

 The book is part of Moorcock's long-running Jerry Cornelius series.
</item 1>

<item 2>
The Days of Perky Pat (collection)
The Days of Perky Pat is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1990 and reprints Volume IV of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 The stories had originally appeared in the magazines "Galaxy Science Fiction", "Science Fiction Stories", "If", "Fantastic Universe", "Fantasy and Science
Fiction", "Fantastic", "Worlds of Tomorrow", "Escapade" and "Amazing Stories".
</item 2>

<item 3>
Douglas Hill
Douglas Arthur Hill (6 April 1935 – 21 June 2007) was a Canadian science fiction author, editor and reviewer.

 He was born in Brandon, Manitoba, the son of a railroad engineer, and was raised in Prince Albert, Saskatchewan.

 An avid science fiction reader from an early age, he studied English at the University of Saskatchewan (where he earned an Honours B.A. in 1957) and at the
University of Toronto.

 He married fellow writer and U. of S. alumna Gail Robinson (writer) in 1958; they moved to Britain in 1959, where he worked as a freelance writer and editor
for Aldus Books.

 In 1967–1968 he served as Assistant Editor of the controversial "New Worlds" science fiction magazine under Michael Moorcock.
</item 3>

<item 4>
Black Blade (song)
"Black Blade" is a song by American rock band Blue Öyster Cult.

 The lyrics were written by Eric Bloom and British science fiction writer Michael Moorcock from the viewpoint of Elric, Moorcock's most famous character.

 Elric wields a sentient, soul-sucking sword named Stormbringer.

 Aside from a set of cryptic, blood-red runes on the blade, the sword is black, hence the name "Black Blade".

 The music was jointly composed by Eric Bloom, lead singer of Blue Öyster Cult, and bass-player John Trivers.

 The song was featured in the Blue Öyster Cult album "Cultösaurus Erectus."

 When Bloom was asked how he got in touch with Moorcock for the song he claims, "I went out of my way to send him a Fan Boy letter.

 He was living in England, and he came over to America, to meet with his publisher.

 He said, “Let's get together.”

 We got together, and bonded, and he started sending me lyrics.

 That is how "Black Blade," "Veteran of Psychic Wars" and "Great Sun Jester" happened.
</item 4>

<item 5>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 5>

<item 6>
The Philip K. Dick Reader
The Philip K. Dick Reader is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Citadel Twilight in 1997.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Imaginative Tales", "Fantastic Universe" and "Space Science
Fiction".

 It is identical in content and order to the edition of volume 3 of the Collected Stories of Philip K. Dick produced by the same publisher apart from the
substitution of three stories in positions 21-23 of 24 and the omission of the end notes in the Collected Stories edition.

 At press time, stories 21 and 24 had already been made into successful movie adaptations and stories 22 and 23 had been optioned.
</item 6>

<item 7>
The Final Programme
The Final Programme is a novel by British science fiction and fantasy writer Michael Moorcock.

 Written in 1965 as the underground culture was beginning to emerge, it was not published for several years.

 Moorcock has stated that publishers at the time considered it was "too freaky".
</item 7>

<item 8>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 8>

<item 9>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 9>

<item 10>
Lois McMaster Bujold
Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.

 She is one of the most acclaimed writers in her field, having won the Hugo Award for best novel four times, matching Robert A. Heinlein's record, not counting
his Retro Hugo.

 Her novella "The Mountains of Mourning" won both the Hugo Award and Nebula Award.

 In the fantasy genre, "The Curse of Chalion" won the Mythopoeic Award for Adult Literature and was nominated for the 2002 World Fantasy Award for best novel,
and both her fourth Hugo Award and second Nebula Award were for "Paladin of Souls".

 In 2011 she was awarded the Skylark Award.

 In 2013 she was awarded the Forry Award.

 In 2017 she won a Hugo Award for Best Series, for the Vorkosigan Saga.
</item 10>

<item 11>
The Chinese Agent
The Chinese Agent (1970) is a comic novel by Michael Moorcock.

 It is a revision of "Somewhere in the Night", which Moorcock published in 1966 under the pseudonym Bill Barclay.

 Although Moorcock is best known as the author of fantasy fiction and science fiction-based parables such as "Behold the Man" and "The Dancers at the End of
Time", here he writes a light-hearted caper that parodies the spy novel genre.
</item 11>

<item 12>
Writers of the Future
Writers of the Future (WOTF) is a science fiction and fantasy story contest that was established by L. Ron Hubbard in the early 1980s.

 A sister contest, Illustrators of the Future, presents awards for science fiction art.

 Hubbard characterized the contest as a way of "giving back" to the field that had defined his professional writing life.

 The contest has no entry fee and is the highest-paying contest for amateur science-fiction and fantasy writers.

 Notable past winners of WOTF include Stephen Baxter, Karen Joy Fowler, James Alan Gardner, Nina Kiriki Hoffman, Jay Lake, Michael H. Payne, Patrick Rothfuss,
Robert Reed, Dean Wesley Smith, Sean Williams, Dave Wolverton, Nancy Farmer, and David Zindell.
</item 12>

<item 13>
Robert Holdstock
Robert Paul Holdstock (2 August 1948 – 29 November 2009) was an English novelist and author best known for his works of Celtic, Nordic, Gothic and Pictish
fantasy literature, predominantly in the fantasy subgenre of mythic fiction.
</item 13>

<item 14>
Warlord of the Air
The Warlord of the Air is a 1971 British alternate history science fiction novel written by Michael Moorcock.

 It concerns the adventures of Oswald Bastable, an Edwardian era soldier stationed in India, and his adventures in an alternate universe, in his own future,
wherein the First World War never happened.

 It is the first part of Moorcock's 'A Nomad of the Time Streams' trilogy and, in its use of speculative technology (such as airships) juxtaposed against an
Edwardian setting, it is widely considered to be one of the first steampunk novels.

 The novel was first published by Ace Books as part of their Ace Science Fiction Specials series.
</item 14>

<item 15>
John Eric Holmes
John Eric Holmes M.D. (February 16, 1930 – March 20, 2010) was an associate professor of neurology at the University of Southern California School of Medicine,
an author and promoter of fantasy role-playing games, a noted fan and enthusiast of Edgar Rice Burroughs, and an American writer of non-fiction, fantasy and
science fiction.

 His father, Wilfred "Jasper" Holmes was also a writer of adventure stories under the pen name Alec Hudson.

 His writings appeared under his full name and under variants such as Eric Holmes and J. Eric Holmes and the pen name Sidney Leland.
</item 15>

<item 16>
Behold the Man (novel)
Behold the Man (1969) is a science fiction novel by British writer Michael Moorcock.

 It originally appeared as a novella in a 1966 issue of "New Worlds"; later, Moorcock produced an expanded version which was first published in 1969 by Allison
& Busby.

 The title derives from the Gospel of John, Chapter 19, Verse 5: "Then Jesus came out, wearing the crown of thorns and the purple robe.

 And Pilate said to them Behold the Man."
</item 16>

<item 17>
William Gibson
William Ford Gibson (born March 17, 1948) is an American-Canadian speculative fiction writer and essayist widely credited with pioneering the science fiction
subgenre known as cyberpunk.

 Beginning his writing career in the late 1970s, his early works were noir, near-future stories that explored the effects of technology, cybernetics, and
computer networks on humans—a "combination of lowlife and high tech"—and helped to create an iconography for the information age before the ubiquity of the
Internet in the 1990s.

 Gibson notably coined the term "cyberspace" in his short story "Burning Chrome" (1982) and later popularized the concept in his acclaimed debut novel
"Neuromancer" (1984).

 These early works have been credited with "renovating" science fiction literature after it had fallen largely into insignificance in the 1970s.
</item 17>

<item 18>
British Fantasy Award
The British Fantasy Awards are administered annually by the British Fantasy Society (BFS) and were first awarded in 1976.

 Prior to that they were known as The August Derleth Fantasy Awards (see August Derleth Award).

 First awarded in 1972 (The Knight of Swords by Michael Moorcock) only for novels, the number of award categories increased and in 1976 the BFS renamed them
collectively the British Fantasy Awards.

 The current award categories are Best Fantasy Novel (the Robert Holdstock Award), Best Horror Novel (the August Derleth Award), Best Novella, Best Short Story,
Best Independent Press, Best Artist, Best Anthology, Best Collection, Best Comic/Graphic Novel, Best Non-Fiction, and Best Newcomer (the Sydney J. Bounds
Award), while the Karl Edward Wagner Award for "important contribution to the genre or the Society" is given at the discretion of the BFS committee.

 The membership of the BFS vote to determine the shortlists of the awards, the winners being decided by juries.
</item 18>

<item 19>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 19>

<item 20>
Epic Pooh
"Epic Pooh" is a 1978 article by the British science fiction writer Michael Moorcock, which reviews the field of epic fantasy, with a particular focus on epic
fantasy written for children.

 In it Moorcock critiques J. R. R. Tolkien's "The Lord of the Rings" for its politically conservative assumptions and for being escapist literature.
</item 20>
=== END ITEM id=8cfaeb255aee7dda ===
