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

=== ITEM id=74b6afbbc99d2332 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States.
  Fact 0.1: WDXQ is currently owned by John Timms.
  Fact 0.2: WDXQ is owned through licensee Central Georgia Radio LLC.
  Fact 0.3: WDXQ's programming is duplicated by FM translator W244CL.
  Fact 0.4: FM translator W244CL operates at 96.7 MHz.
Sentence 1: ``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W. Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy ''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
  Fact 1.0: 'The Devil Went Down to Georgia' is a single by Charlie Daniels from the album Million Mile Reflections.
  Fact 1.1: The B-side of 'The Devil Went Down to Georgia' is 'Rainbow Ride'.
  Fact 1.2: 'The Devil Went Down to Georgia' was released May 21, 1979.
  Fact 1.3: 'The Devil Went Down to Georgia' has the genres bluegrass, country and country rock.
  Fact 1.4: 'The Devil Went Down to Georgia' has a length of 3:34.
  Fact 1.5: 'The Devil Went Down to Georgia' is on the Epic label.
  Fact 1.6: The songwriters of 'The Devil Went Down to Georgia' are Charlie Daniels, Tom Crain, Taz DiGregorio, Fred Edwards, Charles Hayward and James W. Marshall.
  Fact 1.7: The producers of 'The Devil Went Down to Georgia' are John Boylan and Charlie Daniels.
  Fact 1.8: Charlie Daniels' singles chronology lists 'Trudy' (1978), then 'The Devil Went Down to Georgia' (1979), then 'Mississippi' (1979).

Retrieved items:
<item 1>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 1>

<item 2>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 2>

<item 3>
Stay (Black Stone Cherry song)
``Stay ''is a song by American rock band Black Stone Cherry, written by the band along with Joey Moi. Black Stone Cherry recorded it on their 2011 album Between
the Devil and the Deep Blue Sea, produced by Howard Benson.
</item 3>

<item 4>
Something in the Night
Something in the Night is the ninth studio album, and last until 2005's "All in a Good Time", by American country rock band Pure Prairie League, released in
1981.
</item 4>

<item 5>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 5>

<item 6>
Me and Julio Down by the Schoolyard
``Me and Julio Down by the Schoolyard ''is a song by American singer - songwriter Paul Simon. It was the second single from his second self - titled studio
album (1972), released on Columbia Records.
</item 6>

<item 7>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 7>

<item 8>
Pauvres Diables
"Pauvres Diables" is a song by Julio Iglesias recorded in 1979. The song is also commonly known as "Vous les femmes" based on the opening lyrics. The song was
also recorded in Spanish language by Iglesias as "Pobre diablo".
</item 8>

<item 9>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 9>

<item 10>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 10>

<item 11>
My Toot Toot
``My Toot Toot ''also popularly known as`` Do n't Mess with My Toot Toot'' or ``(Do n't Mess with) My Toot Toot ''is a song written by Sidney Simien and
performed by him under his stage name Rockin 'Sidney. Simien wrote the song and released it on the Maison de Soul Records label in Ville Platte, Louisiana. In
October 1984, he included the tune on his third album, My Zydeco Shoes Got the Zydeco Blues, recording the entire album at his home studio in Lake Charles and
playing all the instruments himself.
</item 11>

<item 12>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 12>

<item 13>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 13>

<item 14>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 14>

<item 15>
I Want It All (Queen song)
``I Want It All ''is a song by British rock band Queen, featured on their 1989 studio album The Miracle. Written by guitarist and backing vocalist Brian May
(but credited to Queen) and produced by David Richards, it was released as the first single from the album on 2 May 1989.`` I Want It All'' reached # 3 on both
the UK Singles Chart and the American Billboard Hot Mainstream Rock Tracks chart, # 50 on the Billboard Hot 100 chart and # 1 in other European territories,
including Spain, where Los 40 Principales regularly played the song during the month of July 1989.
</item 15>

<item 16>
Distant Drums (song)
"Distant Drums" is a song which provided US singer Jim Reeves with his only UK No. 1 hit – albeit posthumously – in the United Kingdom in 1966, some two years
after his death in a plane crash on 31 July 1964. The song remained in the UK Singles Chart for 45 weeks. The single also topped the US country chart for four
weeks, becoming his most successful posthumous single.
</item 16>

<item 17>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 17>

<item 18>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 18>

<item 19>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 19>

<item 20>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 20>

<item 21>
WKRP in Cincinnati
The opening theme, a soft rock / pop number called ``WKRP In Cincinnati Main Theme, ''was composed by Tom Wells, with lyrics by series creator Hugh Wilson, and
was performed by Steve Carlisle. An urban legend circulated at the time that Richard Sanders (who had comparable vocal characteristics to Carlisle) had recorded
the song. Wilson stated in the commentary for the first season's DVD set that this was simply not true. (Sanders would later`` sing'' the lyrics in a promo spot
on VH1 for The New WKRP in Cincinnati, which parodied the U2 song, ``Numb. '')
</item 21>

<item 22>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 22>

<item 23>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 23>

<item 24>
You're Gonna Miss Me When I'm Gone
``You're Gonna Miss Me When I'm Gone ''is a song co-written and recorded by American country music duo Brooks & Dunn. It was released in June 1995 as the fourth
single from their third album Waitin 'on Sundown. The song reached the top of the Billboard Hot Country Singles & Tracks chart. This is the third single to
feature Kix Brooks on lead vocals instead of Ronnie Dunn, and the only single of such that was one of Brooks & Dunn's twenty Billboard Number One hits. The song
was written by the duo along with Don Cook.
</item 24>

<item 25>
Devil's Angels
Devil's Angels (also known as The Checkered Flag) is a 1967 American outlaw biker film written by Charles B. Griffith and directed by Daniel Haller. It stars
John Cassavetes.
</item 25>

<item 26>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 26>

<item 27>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 27>

<item 28>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 28>

<item 29>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 29>

<item 30>
Peace in the Valley
``Peace in the Valley ''is a 1937 song written by Thomas A. Dorsey, originally for Mahalia Jackson. The song became a hit in 1951 for Red Foley and the Sunshine
Boys, reaching number seven on the Country & Western Best Seller chart. It was among the first gospel recordings to sell one million copies. Foley's version was
a 2006 entry into the Library of Congress' National Recording Registry.
</item 30>

<item 31>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 31>

<item 32>
Loup Garou (album)
Loup Garou (French for "werewolf") is an album released in 1995 by Willy DeVille. First released in Europe in 1995 on the EastWest label, it was released the
following year in the United States on the Discovery label. It was recorded in Los Angeles and produced by John Philip Shenale, who also produced DeVille’s
"Backstreets of Desire" album.
</item 32>

<item 33>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 33>

<item 34>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 34>

<item 35>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 35>

<item 36>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 36>

<item 37>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 37>

<item 38>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 38>

<item 39>
Dream Walkin'
Dream Walkin' is the fourth studio album from American country music artist Toby Keith. His last studio album for Mercury Records before signing with Dreamworks
Records, it was certified gold by the RIAA for sales of 500,000 copies. The tracks "We Were in Love", "I'm So Happy I Can't Stop Crying", "Dream Walkin'", and
"Double Wide Paradise" were all released as singles. Respectively, these reached #2, #2, #5, and #40 on the Hot Country Songs charts, making this the first
studio album of Keith's career not to produce any Number One hits.
</item 39>

<item 40>
Time Marches On (song)
``Time Marches On ''is a song written by Bobby Braddock, and recorded by American country music artist Tracy Lawrence. It was released in March 1996 as the
second single and title track from his album Time Marches On. It was the fifteenth chart single of his career. It spent three weeks at Number One on the
Billboard country charts in mid-1996, becoming the longest - lasting Number One hit of his career. It also received a Single of the Year nomination from the
Country Music Association in 1996, as well as a Song of the Year nomination for both 1996 and 1997.
</item 40>

<item 41>
Groovy Decay
In 2007, Yep Roc Records remastered "Groovy Decay" and made it available exclusively as a digital download on its website. The download includes the bonus
tracks, "How Do You Work this Thing?", "It Was the Night", and "Falling Leaves", as well as demo versions of four of the album's tracks as previously issued on
"Groovy Decoy". The demo of "Midnight Fish" is the only "Groovy Decoy" track not included on this re-issue.
</item 41>

<item 42>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 42>

<item 43>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 43>

<item 44>
If There Was a Way
If There Was a Way is the fourth album by Dwight Yoakam. Five of its tracks would rise into the Top 40 of the Billboard Hot Country Singles chart in 1991 and
1992. They were "Turn It On, Turn It Up, Turn Me Loose" at No. 11, "You're the One" at No. 5, "Nothing's Changed Here" at No. 15, "It Only Hurts When I Cry" at
No. 7 "Send a Message to My Heart", (a duet with fellow Pikeville, Kentucky native Patty Loveless) at No. 47, and finally the No. 18 "The Heart That You Own".
"Takes a Lot to Rock You" was also made into a music video. The album rose to No. 7 on the Country Albums chart.
</item 44>

<item 45>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 45>

<item 46>
Wolverine Blues
Wolverine Blues is the third studio album by Swedish death metal band Entombed, released on October 4, 1993 by Earache Records. The album displays a completely
different sound from previous releases, combining elements of hard rock, heavy metal, and hardcore punk while still retaining much of their traditional, death
metal roots, in a style that would later be known as death 'n' roll. The band also adopted a mid-tempo groove metal style for this release, similar to that of
American heavy metal band Pantera.
</item 46>

<item 47>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 47>

<item 48>
A Fistful of Alice
A Fistful of Alice is a live album by Alice Cooper. It was released in 1997, and was recorded the previous year at Sammy Hagar's Cabo Wabo club in Cabo San
Lucas, Mexico. Slash plays guitar for part of the album (returning the favor after Cooper guested on "The Garden from the 1991 Guns N' Roses album "Use Your
Illusion I") and Cooper says before the song "Desperado" that it was written about Jim Morrison, who died in 1971, the same year Cooper wrote the song. Also
featured in the album are Rob Zombie on vocals and Sammy Hagar on guitar. The only song from the show that has not been commercially released is the title track
from 1991's "Hey Stoopid". The last song, "Is Anyone Home?", is a studio recording recorded specifically for the album.
</item 48>

<item 49>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 49>

<item 50>
Sky Saxon
In 2008, Saxon and the Seeds collaborated on some new songs and recordings with Billy Corgan of the Smashing Pumpkins. Saxon later appeared in the music video
of the Smashing Pumpkins' song "Superchrist". Sky Saxon's last performance and recording was done in Austin, Texas.
</item 50>

<item 51>
19 Somethin'
"19 Somethin'" is a song written by David Lee and Chris DuBois, and recorded by American country music singer Mark Wills. It was released in September 2002 as
the first single from his "Greatest Hits" album. The song spent six weeks at number one on the Hot Country Songs chart in early 2003. It also reached number 23
on the "Billboard" Hot 100 chart and was the longest-lasting of Wills's Number One hits. The song would go on to become the number two country song of the
Decade on Billboard's Hot Country Songs Chart.
</item 51>

<item 52>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 52>

<item 53>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 53>

<item 54>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 54>

<item 55>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 55>

<item 56>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 56>

<item 57>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 57>

<item 58>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 58>

<item 59>
You Were Mine
"You Were Mine" is a song recorded by American country music group Dixie Chicks. It was released in December 1998 as the fourth single from the album "Wide Open
Spaces". The song hit number one on the U.S. Country singles chart, spending two weeks there in March 1999. It also placed 34th on the Billboard Hot 100 Pop
singles chart, and reached third place on Canada's country music chart.
</item 59>

<item 60>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 60>

<item 61>
Race with the Devil
Race with the Devil is a 1975 American action horror film directed by Jack Starrett, written by Wes Bishop and Lee Frost, and starring Peter Fonda, Warren
Oates, Loretta Swit, and Lara Parker. This was the second of three films Fonda and Oates would star in together ("The Hired Hand" (1971) was their first, and
"92 in the Shade" (1975) was their third). "Race with the Devil" is a hybrid of the horror, action, and car chase genres.
</item 61>

<item 62>
Don't Wanna Fall in Love
``Do n't Wanna Fall in Love ''Single by Jane Child from the album Jane Child Released February 10, 1990 (USA) April 11, 1990 (UK) Format CD single Recorded 1988
- 1989 Genre R&B, synthpop, new jack swing Length 4: 07 Label Warner Bros. Songwriter (s) Jane Child Producer (s) Jane Child Jane Child singles chronology``
Welcome to the Real World'' (1990) ``Do n't Wanna Fall in Love ''(1990)`` Welcome to the Real World (reissue)'' (1990) ``Welcome to the Real World ''(1990)`` Do
n't Wanna Fall in Love'' (1990) ``Welcome to the Real World (reissue) ''(1990)
</item 62>

<item 63>
Happy Days (TV theme)
The song was first recorded in 1974 by Jim Haas with a group of other session singers for the first two seasons. These versions of the song were used only
during the closing credits of Seasons 1 and 2, with an updated version of ``Rock Around the Clock ''by Bill Haley and His Comets used as the opening theme. The
song was re-recorded in 1975 with different lyrics for both the opening and closing credits for Seasons 3 through 10. Pratt & McClain released the song as a
single in 1976 from their album Pratt & McClain Featuring Happy Days. Bobby Arvon recorded an updated version of the song in 1983 for the opening and closing
credits of Season 11, with the same lyrics as the version used for seasons 3 - 10.
</item 63>

<item 64>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 64>

<item 65>
You Can't Take the Honky Tonk Out of the Girl
"You Can't Take the Honky Tonk Out of the Girl" is a song written by Bob DiPiero and Bart Allmand, and recorded by American country music duo Brooks & Dunn. It
was released in September 2003 as the second single from their album "Red Dirt Road". It reached number 3 in early 2004.
</item 65>

<item 66>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 66>

<item 67>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 67>

<item 68>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 68>

<item 69>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 69>

<item 70>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 70>

<item 71>
Red Red Wine
``Red Red Wine ''is a song originally written, performed, and recorded by American singer Neil Diamond in 1967. It is included on Neil's second studio album,
Just for You. The lyrics are sung from the perspective of a person who finds that drinking red wine is the only way to forget his woes.
</item 71>

<item 72>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 72>

<item 73>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 73>

<item 74>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 74>

<item 75>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 75>

<item 76>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 76>

<item 77>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 77>

<item 78>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 78>

<item 79>
The Devil Went Down to Georgia
``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre
Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W.
Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy
''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
</item 79>

<item 80>
What Was I Thinkin'
``What Was I Thinkin '''is a song co-written and recorded by American country music artist Dierks Bentley. It was released in April 2003 as the first single
from his self - titled debut album. The song became his first number one hit on the U.S. Billboard Hot Country Songs charts in September 2003.
</item 80>

<item 81>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 81>

<item 82>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 82>

<item 83>
Dear God (XTC song)
"Dear God" is a song written by Andy Partridge of the English rock band XTC, first released as a non-album single with the A-side "Grass". It was inspired by a
series of books with the same title, seen by Partridge as exploitation of children. The song was originally intended for the album "Skylarking", but left off
due to concerns from Partridge and Virgin Records. After college radio DJs across America picked up the song, US distributor Geffen Records recalled and
re-pressed "Skylarking" with the track included.
</item 83>

<item 84>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 84>

<item 85>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 85>

<item 86>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 86>

<item 87>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 87>

<item 88>
Hard rock
By the end of the decade a distinct genre of hard rock was emerging with bands like Led Zeppelin, who mixed the music of early rock bands with a more hard-edged
form of blues rock and acid rock on their first two albums Led Zeppelin (1969) and Led Zeppelin II (1969), and Deep Purple, who began as a progressive rock
group but achieved their commercial breakthrough with their fourth and distinctively heavier album, In Rock (1970). Also significant was Black Sabbath's
Paranoid (1970), which combined guitar riffs with dissonance and more explicit references to the occult and elements of Gothic horror. All three of these bands
have been seen as pivotal in the development of heavy metal, but where metal further accentuated the intensity of the music, with bands like Judas Priest
following Sabbath's lead into territory that was often "darker and more menacing", hard rock tended to continue to remain the more exuberant, good-time music.
</item 88>

<item 89>
Play That Funky Music
``Play That Funky Music ''Single by Wild Cherry from the album Wild Cherry B - side`` The Lady Wants Your Money'' Released April 1976 Format 7 - inch single
Genre Funk rock Length 5: 00 (album version) 3: 12 (single version) Label Epic Songwriter (s) Rob Parissi Producer (s) Rob Parissi Wild Cherry singles
chronology ``Get Down ''(1973)`` Play That Funky Music'' (1976) ``Baby Do n't You Know ''(1977)`` Get Down'' (1973) ``Play That Funky Music ''(1976)`` Baby Do
n't You Know'' (1977)
</item 89>

<item 90>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 90>

<item 91>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 91>

<item 92>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 92>

<item 93>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 93>

<item 94>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 94>

<item 95>
I Guess I'll Have to Cry, Cry, Cry
"I Guess I'll Have to Cry, Cry, Cry" is a song written and performed by James Brown. Released as a single in 1968, it charted #15 R&B and #55 Pop. The Wailers
recorded a reggae version of the song under the title "My Cup" on their 1970 album "Soul Rebels".
</item 95>

<item 96>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 96>

<item 97>
Under Your Spell Again
"Under Your Spell Again" is a song co-written and recorded by American country music artist Buck Owens. The song peaked at number 4 on the U.S. "Billboard" Hot
Country Singles chart.
</item 97>

<item 98>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 98>

<item 99>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 99>

<item 100>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 100>
=== END ITEM id=74b6afbbc99d2332 ===

=== ITEM id=b1f46c7ffe458462 ===
Gold sentences and facts:
Sentence 0: Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's strong political activism through the mid-1970s.
  Fact 0.0: Al gran sole carico d'amore ('In the Bright Sunshine Heavy with Love') is an opera designated as an 'azione scenica'.
  Fact 0.1: Al gran sole carico d'amore has music by Luigi Nono.
  Fact 0.2: Al gran sole carico d'amore is based mainly on plays by Bertolt Brecht.
  Fact 0.3: Al gran sole carico d'amore also incorporates texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin.
  Fact 0.4: Luigi Nono and Yuri Lyubimov wrote the libretto of Al gran sole carico d'amore.
  Fact 0.5: Al gran sole carico d'amore premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado.
  Fact 0.6: Yuri Lyubimov directed the original production of Al gran sole carico d'amore.
  Fact 0.7: The UK premiere of Al gran sole carico d'amore was at the 32nd Edinburgh Festival in 1978.
  Fact 0.8: In addition to vocal soloists, chorus, and orchestra, the work incorporates taped sounds.
  Fact 0.9: Al gran sole carico d'amore is a product of Nono's strong political activism through the mid-1970s.
Sentence 1: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 1.0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice, 11 October.
  Fact 1.1: Roncalli's journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse.
  Fact 1.2: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 1.3: Roncalli was elected after eleven ballots to succeed the late Pius XII.
  Fact 1.4: Roncalli's election came as no surprise to him.
  Fact 1.5: Roncalli had arrived at the Vatican with a return train ticket to Venice.
Sentence 2: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love Letter", "Una fuga nel 1700"; and "The Dockside of San Marco". He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of the People".
  Fact 2.0: The painter studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice.
  Fact 2.1: In 1873 he exhibited 'Ne sposo ne figlio' and 'Scena famigliare' in Venice.
  Fact 2.2: In 1877 at Paris he exhibited 'Les saltimbanques' and 'Les pingeons de Saint Marc'.
  Fact 2.3: He was active as a painter in Venice.
  Fact 2.4: Among his watercolors are 'Le rondini', exhibited in 1880 at Turin.
  Fact 2.5: Among his watercolors is 'Una calle', exhibited at the 1891 Mostra Triennale of the Brera Academy.
  Fact 2.6: In 1881 at Milan he displayed the paintings 'Mercante di ventagli', 'At the Predica', 'Half-figure of a Girl', and 'Popolana'.
  Fact 2.7: In 1883 in Rome he exhibited 'The Lovers'.
  Fact 2.8: He painted 'Love Letter', 'Una fuga nel 1700', and 'The Dockside of San Marco'.
  Fact 2.9: He sent paintings to Paris in 1877-1878, including 'Pigeons of St Mark', 'El-Mazrama' (Mouchoir of the Sultan), 'Los Saltimbanques', and 'A venetian - A Daughter of the People'.

Retrieved items:
<item 1>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 1>

<item 2>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 2>

<item 3>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 3>

<item 4>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 4>

<item 5>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 5>

<item 6>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 6>

<item 7>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 7>

<item 8>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 8>

<item 9>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 9>

<item 10>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 10>
=== END ITEM id=b1f46c7ffe458462 ===

=== ITEM id=6b677fda7701e4f6 ===
Gold sentences and facts:
Sentence 0: "Friend Like That" is the first single from Hawk Nelson's third album, "Hawk Nelson Is My Friend". It was released on Christmas Eve of 2007. This song is on the Digital Praise PC game Guitar Praise. This song was appearing by the compilation album WOW Hits 2009 and his regular versions.
  Fact 0.0: "Friend Like That" is the first single from Hawk Nelson's third album, "Hawk Nelson Is My Friend".
  Fact 0.1: "Friend Like That" was released on Christmas Eve of 2007.
  Fact 0.2: "Friend Like That" is on the Digital Praise PC game Guitar Praise.
  Fact 0.3: "Friend Like That" appeared on the compilation album WOW Hits 2009.
  Fact 0.4: "Friend Like That" also appeared in Hawk Nelson's regular versions.
Sentence 1: Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the Christian Hot AC/CHR charts.
  Fact 1.0: Dunn left the band, with Steingard replacing him on vocals.
  Fact 1.1: Dunn's departure and Steingard's replacement marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary alternative pop rock.
  Fact 1.2: On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services.
  Fact 1.3: "Made" was released on April 2, 2013.
  Fact 1.4: The release of "Made" was preceded by the release of its debut single "Words" on January 15, 2013.
  Fact 1.5: "Words" featured Bart Millard of MercyMe.
  Fact 1.6: "Words" reached No. 1 on the Christian Hot AC/CHR charts.

Retrieved items:
<item 1>
Friends (Razzy Bailey song)
"Friends" is a song written by Johnny Slate and Danny Morrison, and recorded by American country music artist Razzy Bailey. It was released in March 1981 as the
first single and partial title track from his album "Makin' Friends". "Friends" was released as a double-sided single, with "Anywhere There's a Jukebox" on the
b-side. Both sides of the single peaked at Number One on the Hot Country Songs charts dated for June 6, 1981.
</item 1>

<item 2>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 2>

<item 3>
20th Century Boy
Although the lyrical content of a lot of Marc Bolan's songs is ambiguous, analysis of the multi track recordings of 20th Century Boy reveals the first line of
the song to be ``Friends say it's fine, friends say it's good / Everybody says it's just like Robin Hood, ''and not the often misquoted``... just like rock 'n'
roll.''
</item 3>

<item 4>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 4>

<item 5>
Marcia Griffiths & Friends
Marcia Griffiths & Friends is a studio album by a Jamaican reggae female singer, Marcia Griffiths, released on October 30, 2012, under VP Records. No other
female vocalist has charted hits in as wide a range of styles in the genre, and the album was released as a tribute to this great lady, Marcia Griffiths, a one
of a kind of performer with a truly unique history in the music. Penthouse productions presents the album as two CD collection "Marcia Griffiths & Friends",
with 38 duets recorded in collaboration with the label.
</item 5>

<item 6>
Friend Like That
"Friend Like That" is the first single from Hawk Nelson's third album, "Hawk Nelson Is My Friend". It was released on Christmas Eve of 2007. This song is on the
Digital Praise PC game Guitar Praise. This song was appearing by the compilation album WOW Hits 2009 and his regular versions.
</item 6>

<item 7>
Like a Love?
"Like a Love?" is the eighth single released by Japanese singer Ami Suzuki under label Avex Trax. It was released in July 2006.
</item 7>

<item 8>
Friends with Benefits (film)
Friends with Benefits is a 2011 American romantic comedy film directed by Will Gluck, and starring Justin Timberlake and Mila Kunis in the lead roles. The film
features Patricia Clarkson, Jenna Elfman, Bryan Greenberg, Nolan Gould, Richard Jenkins, and Woody Harrelson in supporting roles. The plot revolves around Dylan
Harper (Timberlake) and Jamie Rellis (Kunis), who meet in New York City, and naively believe adding sex to their friendship will not lead to complications. Over
time, they begin to develop deep mutual feelings for each other, only to deny it each time they are together.
</item 8>

<item 9>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 9>

<item 10>
Friend Like Me
``Friend Like Me ''is a song from the 1992 Disney film Aladdin. It was performed by Robin Williams in his role as the Genie. The song was nominated for the
Academy Award for Best Original Song at the 65th Academy Awards and the Golden Globe Award for Best Original Song at the 50th Golden Globe Awards in 1993.
</item 10>
=== END ITEM id=6b677fda7701e4f6 ===
