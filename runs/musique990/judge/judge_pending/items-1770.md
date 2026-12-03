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

This file has 1 items.

=== ITEM id=3cfb7459fa719625 ===
Gold sentences and facts:
Sentence 0: "That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
  Fact 0.0: 'That Wasn't Me' is a song by American recording artist Brandi Carlile.
  Fact 0.1: 'That Wasn't Me' serves as the lead single off Carlile's fourth studio album, 'Bear Creek'.
Sentence 1: ``The Story ''is a song released as a single by American folk rock singer Brandi Carlile, written by Phil Hanseroth, from her 2007 album The Story. It was featured in Grey's Anatomy in 2007 and is on Grey's Anatomy Soundtrack album 3 (released September 11).
  Fact 1.0: 'The Story' is a song released as a single by American folk rock singer Brandi Carlile.
  Fact 1.1: 'The Story' was written by Phil Hanseroth.
  Fact 1.2: 'The Story' is from Carlile's 2007 album The Story.
  Fact 1.3: 'The Story' was featured in Grey's Anatomy in 2007.
  Fact 1.4: 'The Story' is on Grey's Anatomy Soundtrack album 3.
  Fact 1.5: Grey's Anatomy Soundtrack album 3 was released on September 11.

Retrieved items:
<item 1>
The Story (song)
``The Story ''is a song released as a single by American folk rock singer Brandi Carlile, written by Phil Hanseroth, from her 2007 album The Story. It was
featured in Grey's Anatomy in 2007 and is on Grey's Anatomy Soundtrack album 3 (released September 11).
</item 1>

<item 2>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 2>

<item 3>
The Littlest Hobo
Plots ranged from the simple ``dog - helps - person ''stories to secret agent - type adventures. The series theme song,`` Maybe Tomorrow'', was sung by Terry
Bush. In 2005, Bush commercially released the song on his debut album, entitled Maybe Tomorrow. The song was later used in a 2011 Dulux paint advertisement.
Additionally, in 2017, the song was in a Canada 150 Co-Op stores advertisement.
</item 3>

<item 4>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 4>

<item 5>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 5>

<item 6>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 6>

<item 7>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 7>

<item 8>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 8>

<item 9>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 9>

<item 10>
That Wasn't Me
"That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
</item 10>

<item 11>
You Can't Take the Honky Tonk Out of the Girl
"You Can't Take the Honky Tonk Out of the Girl" is a song written by Bob DiPiero and Bart Allmand, and recorded by American country music duo Brooks & Dunn. It
was released in September 2003 as the second single from their album "Red Dirt Road". It reached number 3 in early 2004.
</item 11>

<item 12>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 12>

<item 13>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 13>

<item 14>
WKRP in Cincinnati
The opening theme, a soft rock / pop number called ``WKRP In Cincinnati Main Theme, ''was composed by Tom Wells, with lyrics by series creator Hugh Wilson, and
was performed by Steve Carlisle. An urban legend circulated at the time that Richard Sanders (who had comparable vocal characteristics to Carlisle) had recorded
the song. Wilson stated in the commentary for the first season's DVD set that this was simply not true. (Sanders would later`` sing'' the lyrics in a promo spot
on VH1 for The New WKRP in Cincinnati, which parodied the U2 song, ``Numb. '')
</item 14>

<item 15>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 15>

<item 16>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 16>

<item 17>
Stuck in the Middle with You
``Stuck in the Middle ''was released on Stealers Wheel's 1972 eponymous debut album. Gerry Rafferty provided the lead vocals, with Joe Egan singing harmony. It
was produced by Jerry Leiber and Mike Stoller. Rafferty's lyrics are a dismissive tale of a music industry cocktail party written and performed as a pastiche of
Bob Dylan.
</item 17>

<item 18>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 18>

<item 19>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 19>

<item 20>
Grown Men Don't Cry
"Grown Men Don't Cry" is a song written by Tom Douglas and Steve Seskin and recorded by American country music artist Tim McGraw. It was released in April 2001
as the first single from McGraw's 2001 album "Set This Circus Down". The song reached number one on the US "Billboard" Hot Country Singles & Tracks (now Hot
Country Songs) chart and peaked at number 25 on the "Billboard" Hot 100.
</item 20>

<item 21>
My Toot Toot
``My Toot Toot ''also popularly known as`` Do n't Mess with My Toot Toot'' or ``(Do n't Mess with) My Toot Toot ''is a song written by Sidney Simien and
performed by him under his stage name Rockin 'Sidney. Simien wrote the song and released it on the Maison de Soul Records label in Ville Platte, Louisiana. In
October 1984, he included the tune on his third album, My Zydeco Shoes Got the Zydeco Blues, recording the entire album at his home studio in Lake Charles and
playing all the instruments himself.
</item 21>

<item 22>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 22>

<item 23>
No Souvenirs
"No Souvenirs" is a 1989 song by Melissa Etheridge and the second single of her second album "Brave and Crazy".
</item 23>

<item 24>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 24>

<item 25>
If There Was a Way
If There Was a Way is the fourth album by Dwight Yoakam. Five of its tracks would rise into the Top 40 of the Billboard Hot Country Singles chart in 1991 and
1992. They were "Turn It On, Turn It Up, Turn Me Loose" at No. 11, "You're the One" at No. 5, "Nothing's Changed Here" at No. 15, "It Only Hurts When I Cry" at
No. 7 "Send a Message to My Heart", (a duet with fellow Pikeville, Kentucky native Patty Loveless) at No. 47, and finally the No. 18 "The Heart That You Own".
"Takes a Lot to Rock You" was also made into a music video. The album rose to No. 7 on the Country Albums chart.
</item 25>

<item 26>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 26>

<item 27>
Tryin' to Live My Life Without You
``Trying to Live My Life Without You ''or`` Tryin 'to Live My Life Without You'' is a song written by Eugene Williams, originally popularized by soul singer
Otis Clay. In early 1973 it reached # 102 on the Billboard Bubbling Under chart. It has since been covered by several other artists, most notably Bob Seger on
his 1981 Nine Tonight album, and Brinsley Schwarz. On February 17, 1973, Clay performed the song on Soul Train.
</item 27>

<item 28>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 28>

<item 29>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 29>

<item 30>
Arthur's Theme (Best That You Can Do)
``Arthur's Theme (Best That You Can Do) ''is a song performed and co-written by American singer - songwriter Christopher Cross, which was the main theme for the
1981 film Arthur starring Dudley Moore and Liza Minnelli. The song won the Oscar for Best Original Song in 1982. In the US, it reached number one on the
Billboard Hot 100 and on the Hot Adult Contemporary charts during October 1981, remaining at the top on the Hot 100 for three consecutive weeks. Overseas, it
also went to number one on the VG - lista chart in Norway, and was a top ten hit in several other countries. The song became the second and last American number
one hit by Christopher Cross. It was included as a bonus track only on the CD & Cassette versions of his second album Another Page, released in 1983.
</item 30>

<item 31>
Theme from The Greatest American Hero (Believe It or Not)
``Believe It or Not ''is a song composed by Mike Post (music) and Stephen Geyer (lyrics) and sung by American singer Joey Scarbury. It serves as the theme song
for the television series The Greatest American Hero. The track was later included on Scarbury's 1981 debut album America's Greatest Hero.
</item 31>

<item 32>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 32>

<item 33>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 33>

<item 34>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 34>

<item 35>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 35>

<item 36>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 36>

<item 37>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 37>

<item 38>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 38>

<item 39>
New Kid in Town
``New Kid in Town ''is a song by the Eagles from their 1976 studio album Hotel California. It was written by Don Henley, Glenn Frey and J.D. Souther. Released
as the first single from the album, the song became a number - one hit in the US, and number 20 in the UK. The single version has an earlier fade - out than the
album version. The song features Glenn Frey singing the lead vocals, with Don Henley singing main harmony vocals. Randy Meisner plays the guitarrón mexicano,
Don Felder plays electric guitars, and Joe Walsh plays the electric piano and organ parts. The song won the Grammy Award for Best Vocal Arrangement for Two or
More Voices.
</item 39>

<item 40>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 40>

<item 41>
You Were Mine
"You Were Mine" is a song recorded by American country music group Dixie Chicks. It was released in December 1998 as the fourth single from the album "Wide Open
Spaces". The song hit number one on the U.S. Country singles chart, spending two weeks there in March 1999. It also placed 34th on the Billboard Hot 100 Pop
singles chart, and reached third place on Canada's country music chart.
</item 41>

<item 42>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 42>

<item 43>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 43>

<item 44>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 44>

<item 45>
19 Somethin'
"19 Somethin'" is a song written by David Lee and Chris DuBois, and recorded by American country music singer Mark Wills. It was released in September 2002 as
the first single from his "Greatest Hits" album. The song spent six weeks at number one on the Hot Country Songs chart in early 2003. It also reached number 23
on the "Billboard" Hot 100 chart and was the longest-lasting of Wills's Number One hits. The song would go on to become the number two country song of the
Decade on Billboard's Hot Country Songs Chart.
</item 45>

<item 46>
The Trouble with the Truth (song)
"The Trouble with the Truth" is a song written by Gary Nicholson, and recorded by American country music artist Patty Loveless. It was released in April 1997 as
the fifth and final single and title track from her album "The Trouble with the Truth".
</item 46>

<item 47>
What's in It for Me
"What's in It for Me" is a song written by Gary Burr and John Jarrard, and recorded by American country music artist John Berry. It was released in June 1994 as
the fourth single from the album "John Berry". The song reached number 5 on the U.S. "Billboard" Hot Country Singles & Tracks chart and peaked at number 2 on
the Canadian "RPM" Country Tracks chart.
</item 47>

<item 48>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 48>

<item 49>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 49>

<item 50>
The Truth About Men
The Truth About Men is the eighth studio album released by American country music artist Tracy Byrd and written by Paul Overstreet, Rory Lee Feek and Tim
Johnson. Released in 2003 as his final album for RCA Nashville, it features the singles "The Truth About Men", "Drinkin' Bone", and "How'd I Wind Up in
Jamaica". Before its release, Byrd charted in the country top 40 with the single "Lately (Been Dreamin' 'bout Babies)", which does not appear on the album.
</item 50>

<item 51>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 51>

<item 52>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 52>

<item 53>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 53>

<item 54>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 54>

<item 55>
What Would Your Memories Do
"What Would Your Memories Do" is a song written by Dean Dillon and Hank Cochran, and recorded by American country music artist Vern Gosdin. It was released in
July 1984 as the second single from his album "There Is a Season". The song peaked at number 10 on the "Billboard" Hot Country Singles chart.
</item 55>

<item 56>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 56>

<item 57>
Pure BS
Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles
"Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was
released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
</item 57>

<item 58>
Same Old Lang Syne
``Same Old Lang Syne ''is a song written and sung by Dan Fogelberg released as a single in 1980. It was also included on his 1981 album The Innocent Age. The
song is an autobiographical narrative ballad told in the first person and tells the story of two long - ago romantic interests meeting by chance in a grocery
store on Christmas Eve. The song peaked at # 9 on the Billboard Hot 100 Chart and is now frequently played during the holiday season and alongside traditional
Christmas songs.
</item 58>

<item 59>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 59>

<item 60>
I'm Not Lisa
``I'm Not Lisa ''is a country music song written and recorded by American country artist Jessi Colter. It was released as a single on January 16, 1975, by
Capitol Records.`` I'm Not Lisa'' would become Colter's first major hit as a solo artist.
</item 60>

<item 61>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 61>

<item 62>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 62>

<item 63>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 63>

<item 64>
Sing Me a Song
"Sing Me a Song" was the Dutch entry in the Eurovision Song Contest 1983, performed in Dutch (with the exception of the English of the title) by Bernadette.
</item 64>

<item 65>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 65>

<item 66>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 66>

<item 67>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 67>

<item 68>
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 68>

<item 69>
If You See Him/If You See Her
``If You See Him / If You See Her ''is a song written by Terry McBride, Jennifer Kimball and Tommy Lee James, and recorded by American country music artist Reba
McEntire, along with the duo Brooks & Dunn. It served as the title track to each artist's respective 1998 albums (If You See Him for Reba, and If You See Her
for Brooks & Dunn), both released on June 2 of that year. The song was concurrently promoted and distributed by both artists' labels: MCA Nashville and Arista
Nashville, then the respective labels for McEntire and Brooks & Dunn. It is the only single to feature both Kix Brooks & Ronnie Dunn on vocals.
</item 69>

<item 70>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 70>

<item 71>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 71>

<item 72>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 72>

<item 73>
Life Happened
Life Happened is the second studio album by American country music artist Tammy Cochran. It was released in 2002 by Epic Records and peaked at #11 on the
"Billboard" Top Country Albums chart. The album includes the singles "Life Happened," "Love Won't Let Me" and "What Kind of Woman Would I Be."
</item 73>

<item 74>
Love Someone Like Me
"Love Someone Like Me" is a song co-written and recorded by American country music artist Holly Dunn. It was released in May 1987 as the first single from the
album "Cornerstone". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart. The song was written by Dunn and Radney Foster.
</item 74>

<item 75>
What Was I Thinkin'
``What Was I Thinkin '''is a song co-written and recorded by American country music artist Dierks Bentley. It was released in April 2003 as the first single
from his self - titled debut album. The song became his first number one hit on the U.S. Billboard Hot Country Songs charts in September 2003.
</item 75>

<item 76>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 76>

<item 77>
Glad to Be Unhappy
"Glad to Be Unhappy" is a popular song composed by Richard Rodgers, with lyrics by Lorenz Hart. It was introduced in their 1936 musical "On Your Toes" by Doris
Carson and David Morris, although it was not popular at the time, as there was only one 1936 recording of the tune. In the 1937 London production, it was sung
by Gina Malo and Eddie Pola. The song was performed in the 1954 Broadway revival by Kay Coulter and Joshua Shelley.
</item 77>

<item 78>
It's Garry Shandling's Show
The series' theme song was ``This is the Theme to Garry's Show '', sung by Los Angeles musician Bill Lynch. The song's lyrics are self - referential, explaining
how the song came to be (`` Garry called me up and asked if I would write his theme song'') and asking what the listener thinks of it.
</item 78>

<item 79>
He Wasn't Man Enough
"He Wasn't Man Enough" is a song by American R&B recording artist and songwriter Toni Braxton and released by LaFace Records on March 7, 2000 as the lead single
from her third studio album, "The Heat" (2000). The song was produced by Rodney "Darkchild" Jerkins. "He Wasn't Man Enough" is an uptempo dance-pop and R&B
inspired song that differs in genre from Braxton's previous ballads.
</item 79>

<item 80>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 80>

<item 81>
How Little We Know
``How Little We Know ''is a song written by written by Hoagy Carmichael and Johnny Mercer for the 1944 film To Have and Have Not, where it is performed by the
character`` Slim'' played by Lauren Bacall. A young Andy Williams recorded the song for the film as a possible alternative track to dub Bacall's low voice.
Bacall said they used her singing. After the film's release it was a hit recording sung by Judy Johnson.
</item 81>

<item 82>
You're Gonna Miss Me When I'm Gone
``You're Gonna Miss Me When I'm Gone ''is a song co-written and recorded by American country music duo Brooks & Dunn. It was released in June 1995 as the fourth
single from their third album Waitin 'on Sundown. The song reached the top of the Billboard Hot Country Singles & Tracks chart. This is the third single to
feature Kix Brooks on lead vocals instead of Ronnie Dunn, and the only single of such that was one of Brooks & Dunn's twenty Billboard Number One hits. The song
was written by the duo along with Don Cook.
</item 82>

<item 83>
The Fightin' Side of Me
``The Fightin 'Side of Me ''is a song written and performed by American country music artist Merle Haggard. It was released in December 1969 as the first single
and title track from the album The Fightin' Side of Me. The song became one of the most famous of his career.
</item 83>

<item 84>
I Got a Feelin' (Billy Currington song)
"I Got a Feelin'" is a song co-written and recorded by American country music singer Billy Currington. It was released in January 2004 as the second and final
single from his 2003 self-titled debut album. The song peaked at number 5 on the U.S. "Billboard" Hot Country Songs chart in mid-2004. It also reached number 50
on the "Billboard" Hot 100. Currington wrote this song with Casey Beathard and Carson Chamberlain.
</item 84>

<item 85>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 85>

<item 86>
Groovy Situation
"Groovy Situation" is a 1969 song written by Russell Lewis and Herman Davis, and first recorded by Mel and Tim. It became a hit single when recorded by Gene
Chandler on Mercury Records in 1970, in a version produced by Chandler.
</item 86>

<item 87>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 87>

<item 88>
We Don't Talk Anymore (Charlie Puth song)
``We Do n't Talk Anymore ''is a song produced and performed by American singer Charlie Puth from his debut studio album Nine Track Mind (2016). It contains
guest vocals from Selena Gomez. Jacob Kasher co-wrote the track with the artists. The song was released on May 24, 2016, as the third and final single from the
album. Musically, it is a pop song with tropical - inspired production.
</item 88>

<item 89>
Friend Like Me
``Friend Like Me ''is a song from the 1992 Disney film Aladdin. It was performed by Robin Williams in his role as the Genie. The song was nominated for the
Academy Award for Best Original Song at the 65th Academy Awards and the Golden Globe Award for Best Original Song at the 50th Golden Globe Awards in 1993.
</item 89>

<item 90>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 90>

<item 91>
Happiness Is You
Happiness Is You is the 24th album by country singer Johnny Cash, released on Columbia Records in 1966 (see 1966 in music). It contains, among others, "Guess
Things Happen That Way", a re-recording of one of Cash's earliest Sun songs. The record reached No. 10 on the Country charts. The LP was originally to be titled
"That's What You Get For Lovin' Me", taking its title from the Gordon Lightfoot tune included in the album, and promo copies and some early commercial pressings
show this title on the label.
</item 91>

<item 92>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 92>

<item 93>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 93>

<item 94>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 94>

<item 95>
Me and Julio Down by the Schoolyard
``Me and Julio Down by the Schoolyard ''is a song by American singer - songwriter Paul Simon. It was the second single from his second self - titled studio
album (1972), released on Columbia Records.
</item 95>

<item 96>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 96>

<item 97>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 97>

<item 98>
You're the Best Thing That Ever Happened to Me
``You're the Best Thing That Ever Happened To Me ''Single by Ray Price from the album You're the Best Thing That Ever Happened To Me B - side`` What Kind of
Love is This'' Released July 1973 (U.S.) Format 7 ''Recorded ca. May 1973 Genre Country Length 3: 50 Label Columbia 45889 Songwriter (s) Jim Weatherly Producer
(s) Don Law Ray Price singles chronology ``She's Got to Be a Saint'' (1972)`` You're the Best Thing That Ever Happened To Me ''(1973) ``Storms of Troubled
Times'' (1974)`` She's Got to Be a Saint ''(1972) ``You're the Best Thing That Ever Happened to Me'' (1973)`` Storms of Troubled Times ''(1974)
</item 98>

<item 99>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 99>

<item 100>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 100>
=== END ITEM id=3cfb7459fa719625 ===
