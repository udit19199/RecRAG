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

=== ITEM id=54c4df9bd505caa3 ===
Gold sentences and facts:
Sentence 0: Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
  Fact 0.0: Cynthia Lillian Lennon (née Powell) was born on 10 September 1939.
  Fact 0.1: Cynthia Lillian Lennon died on 1 April 2015.
  Fact 0.2: Cynthia Lillian Lennon was the first wife of English musician John Lennon.
  Fact 0.3: Cynthia Lillian Lennon was the mother of Julian Lennon.
  Fact 0.4: Cynthia Lillian Lennon grew up in the middle-class section of Hoylake.
  Fact 0.5: Hoylake is on the Wirral Peninsula in North West England.
  Fact 0.6: Cynthia Lillian Lennon was accepted into the Junior Art School at the age of 12.
  Fact 0.7: Cynthia Lillian Lennon was later enrolled in the Liverpool College of Art.
  Fact 0.8: John Lennon also attended the Liverpool College of Art.
  Fact 0.9: A meeting between Cynthia Lillian Lennon and John Lennon in a calligraphy class led to their relationship.
Sentence 1: ``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song shifts to a fade - out coda that lasts for more than four minutes.
  Fact 1.0: "Hey Jude" is a song by the English rock band the Beatles.
  Fact 1.1: "Hey Jude" was written by Paul McCartney.
  Fact 1.2: "Hey Jude" is credited to Lennon–McCartney.
  Fact 1.3: The ballad "Hey Jude" evolved from "Hey Jules".
  Fact 1.4: "Hey Jules" was a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce.
  Fact 1.5: "Hey Jude" begins with a verse-bridge structure.
  Fact 1.6: The verse-bridge structure of "Hey Jude" incorporates McCartney's vocal performance and piano accompaniment.
  Fact 1.7: Further instrumentation is added to "Hey Jude" as the song progresses.
  Fact 1.8: After the fourth verse, "Hey Jude" shifts to a fade-out coda.
  Fact 1.9: The fade-out coda of "Hey Jude" lasts for more than four minutes.

Retrieved items:
<item 1>
When I'm Sixty-Four
Paul McCartney -- lead and backing vocals, bass guitar, piano John Lennon -- backing vocals, lead guitar George Harrison -- backing vocals, guitar Ringo Starr
-- drums, tubular bells Robert Burns, Henry MacKenzie, Frank Reidy -- two clarinets, bass clarinet
</item 1>

<item 2>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 2>

<item 3>
The Beatles
The Beatles were an English rock band formed in Liverpool in 1960. With members John Lennon, Paul McCartney, George Harrison and Ringo Starr, they became widely
regarded as the foremost and most influential act of the rock era. Rooted in skiffle, beat and 1950s rock and roll, the Beatles later experimented with several
musical styles, ranging from pop ballads and Indian music to psychedelia and hard rock, often incorporating classical elements and unconventional recording
techniques in innovative ways. In 1963 their enormous popularity first emerged as ``Beatlemania ''; as the group's music grew in sophistication, led by primary
songwriters Lennon and McCartney, the band were integral to pop music's development into an art form and came to be perceived as an embodiment of the ideals
shared by the counterculture of the 1960s.
</item 3>

<item 4>
Blues for We
Blues for We is the third album by American blues guitarist Mel Brown (guitarist) recorded in 1969 for the Impulse! label.
</item 4>

<item 5>
Cold Turkey
"Cold Turkey" is a song written by John Lennon, released as a single in 1969 by the Plastic Ono Band on Apple Records, catalogue Apples 1001 in the United
Kingdom, Apple 1813 in the United States. It is the second solo single issued by Lennon, and it peaked at number 30 on the "Billboard" Hot 100 and number 14 on
the UK Singles Chart. The song's first appearance on an album was "Live Peace in Toronto 1969" where the song had been performed live on 13 September 1969 with
Lennon reading the lyrics off a clip-board.
</item 5>

<item 6>
I Think I Love You
``I Think I Love You ''is a song composed by songwriter Tony Romeo in 1970. It was released as the debut single by The Partridge Family pop group, featuring
David Cassidy on lead vocals and Shirley Jones on background vocals. The Partridge Family version was a number - one hit on the Billboard Hot 100 in November
1970. The alternative rock band Voice of the Beehive scored a hit cover version of their own in 1991. There have also been many other cover versions of this
song, most notably, Perry Como, Kaci, Katie Cassidy, Paul Westerberg, Constantine Maroulis, and the new In Search of the Partridge Family cast on VH1.
</item 6>

<item 7>
A Kid for Two Farthings
A Kid for Two Farthings is a 1953 novel by the British writer Wolf Mankowitz, based on the author's experiences of growing up within a Jewish community in
London's East End.
</item 7>

<item 8>
New Kid in Town
``New Kid in Town ''is a song by the Eagles from their 1976 studio album Hotel California. It was written by Don Henley, Glenn Frey and J.D. Souther. Released
as the first single from the album, the song became a number - one hit in the US, and number 20 in the UK. The single version has an earlier fade - out than the
album version. The song features Glenn Frey singing the lead vocals, with Don Henley singing main harmony vocals. Randy Meisner plays the guitarrón mexicano,
Don Felder plays electric guitars, and Joe Walsh plays the electric piano and organ parts. The song won the Grammy Award for Best Vocal Arrangement for Two or
More Voices.
</item 8>

<item 9>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 9>

<item 10>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 10>

<item 11>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 11>

<item 12>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 12>

<item 13>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 13>

<item 14>
The Beauty of Hindsight
The Beauty of Hindsight is the thirteenth studio album by the British singer Judie Tzuke. Released in 2003, it is the first covers album of Tzuke's career and
features songs previously recorded by The Beatles, Crowded House, Smokey Robinson, Jackson Browne, Neil Young, and Elton John (who had signed Tzuke to his
record company Rocket Records in the 1970s).
</item 14>

<item 15>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 15>

<item 16>
Giannis Poulopoulos
Poulopoulos sang regularly in a music hall in Plaka. He recorded four or five 45rpm disks for Columbia Records, which are now difficult to find as he soon
agreed to record for Lyra, for whom he recorded three songs by Mikis Theodorakis. In 1965 he was the first performer of four songs written by Manos Loïzos.
Around the same time he also had a successful hit with "Mi mu thymonis matia mou" (Don't be angry with me, my love) composed by Stavros Koujioumtzis.
</item 16>

<item 17>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 17>

<item 18>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 18>

<item 19>
Mary's Boy Child
"Mary's Boy Child" is a 1956 Christmas song, written by Jester Hairston. It is widely performed as a Christmas carol.
</item 19>

<item 20>
I Want to Hold Your Hand
``I Want to Hold Your Hand ''is a song by the English rock band the Beatles. Written by John Lennon and Paul McCartney, and recorded in October 1963, it was the
first Beatles record to be made using four - track equipment.
</item 20>

<item 21>
You'll Be in My Heart
``You'll Be in My Heart ''Single by Phil Collins from the album Tarzan: An Original Walt Disney Records Soundtrack B - side`` Trashin 'the Camp'' Released June
15, 1999 Format CD single Recorded 1998 Genre Pop rock Length 4: 17 Label Walt Disney Songwriter (s) Phil Collins Producer (s) Phil Collins, Rob Cavallo Phil
Collins singles chronology ``True Colors ''(1998)`` You'll Be in My Heart'' (1999) ``Strangers Like Me ''(1999)
</item 21>

<item 22>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 22>

<item 23>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 23>

<item 24>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 24>

<item 25>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 25>

<item 26>
Cups (song)
``Cups ''is a version of the 1931 Carter Family song`` When I'm Gone'', usually performed a cappella with a cup used to provide percussion, as in the cup game.
It was first performed this way in a YouTube video by Lulu and The Lampshades in 2009 (under the title ``You're Gonna Miss Me ''). Composition of the song is
credited to A.P. Carter and Luisa Gerstein of Lulu and the Lampshades.
</item 26>

<item 27>
I Guess I'll Have to Cry, Cry, Cry
"I Guess I'll Have to Cry, Cry, Cry" is a song written and performed by James Brown. Released as a single in 1968, it charted #15 R&B and #55 Pop. The Wailers
recorded a reggae version of the song under the title "My Cup" on their 1970 album "Soul Rebels".
</item 27>

<item 28>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 28>

<item 29>
Freedom (Paul McCartney song)
"Freedom" is a song written and recorded by Paul McCartney in response to the September 11 attacks in 2001. McCartney was in New York City at the time of the
attacks and witnessed the event while sitting in a plane parked on the tarmac at New York's John F. Kennedy Airport.
</item 29>

<item 30>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 30>

<item 31>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 31>

<item 32>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 32>

<item 33>
For Someone I Love
For Someone I Love is an album by vibraphonist Milt Jackson featuring big band performances arranged by Melba Liston recorded in 1963 and released on the
Riverside label.
</item 33>

<item 34>
Cynthia Lennon
Cynthia Lillian Lennon ("née" Powell; 10 September 1939 – 1 April 2015) was the first wife of English musician John Lennon and mother of Julian Lennon. She grew
up in the middle-class section of Hoylake, on the Wirral Peninsula in North West England. At the age of 12, she was accepted into the Junior Art School and was
later enrolled in the Liverpool College of Art. John Lennon also attended the college; a meeting with Powell in a calligraphy class led to their relationship.
</item 34>

<item 35>
On the Good Ship Lollipop
``On the Good Ship Lollipop ''was the signature song of child actress Shirley Temple. Temple first sang it in the 1934 movie Bright Eyes. The song was composed
by Richard A. Whiting and the lyrics were supplied by Sidney Clare.
</item 35>

<item 36>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 36>

<item 37>
Both Sides, Now
``Both Sides, Now ''is a song by Joni Mitchell, and one of her best - known songs. First recorded by Judy Collins in 1967, Collins' version was a top - ten hit
on the U.S. singles chart during the fall of 1968. It subsequently appeared on Mitchell's 1969 album Clouds. Mitchell re-recorded the song in a lush,
orchestrated fashion for her 2000 album Both Sides Now. In April 2000, Mitchell sang the song with a 70 - piece orchestra at the end of an all - star
celebration for her at the Hammerstein Ballroom in New York City.
</item 37>

<item 38>
Anna (Go to Him)
John Lennon -- vocals, acoustic rhythm guitar Paul McCartney -- bass, backing vocals George Harrison -- lead guitar, backing vocals Ringo Starr -- drums
</item 38>

<item 39>
Hannah Banana
She added that she is a fan herself, and ``was very impressed by the way Family Guy developed the episode, ''and thought it was`` a huge compliment for them to
refer to Miley as the ``perfect popstar.'' ''After voicing Cyrus, Marie was called back to Family Guy to voice Meg's friend Beth for`` several upcoming
episodes.'' Marie described Beth as a girl that is ``rarely addressed in conversation but loves to chime in whenever she can. ''The song in the episode sung by
Cyrus was written by Chevapravatdumrong, and composed and performed by Family Guy composer Walter Murphy.
</item 39>

<item 40>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 40>

<item 41>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 41>

<item 42>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 42>

<item 43>
20th Century Boy
Although the lyrical content of a lot of Marc Bolan's songs is ambiguous, analysis of the multi track recordings of 20th Century Boy reveals the first line of
the song to be ``Friends say it's fine, friends say it's good / Everybody says it's just like Robin Hood, ''and not the often misquoted``... just like rock 'n'
roll.''
</item 43>

<item 44>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 44>

<item 45>
M.F. Horn Two
M.F. Horn Two is a 1972 big band jazz album by Canadian jazz trumpeter Maynard Ferguson. It features cover versions of many songs that were popular in the years
leading up to its production, including: "Theme from Shaft" by Isaac Hayes, "Country Road" by James Taylor, "Mother" by John Lennon, "Spinning Wheel" by David
Clayton-Thomas and "Hey Jude" by The Beatles. It also features a track called "Free Wheeler" written by another highly regarded jazz trumpeter and flugelhorn
player, Kenny Wheeler.
</item 45>

<item 46>
Haven't Met You Yet
``Have n't Met You Yet ''is the first single from Canadian singer Michael Bublé's fourth album, Crazy Love, released on August 31, 2009. According to Bublé, the
single and its official music video are`` about everyone's dream of finding a relationship and love.'' Bublé co-wrote ``Have n't Met You Yet ''with Alan Chang
and Amy Foster - Gilles, and dedicated it to his then fiancée and now wife, Luisana Lopilato (who appears as his love interest in the music video).
</item 46>

<item 47>
You'll Never Walk Alone
The song is also sung at association football clubs around the world, where it is performed by a massed chorus of supporters on matchday; this tradition began
at Liverpool F.C. after the chart success of the 1963 single of the song by the local Liverpool group Gerry and the Pacemakers.
</item 47>

<item 48>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 48>

<item 49>
One-Trick Pony (album)
One-Trick Pony, Paul Simon's fifth solo studio album, was released in 1980. It was Simon's first album for Warner Bros. Records, and his first new studio album
since 1975's "Still Crazy After All These Years." His back catalog from Columbia Records would also move to Warner Bros. as a result of his signing with the
label.
</item 49>

<item 50>
Gift of Screws
Gift of Screws is the fifth solo album by American musician and Fleetwood Mac vocalist/guitarist Lindsey Buckingham, and was released on September 15, 2008.
"Gift of Screws" peaked at #48 on the Billboard 200 album chart in September 2008. Additionally, it also reached number #15 on the Billboard Rock Album Chart.
</item 50>

<item 51>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 51>

<item 52>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 52>

<item 53>
Break-up of the Beatles
The break - up of the Beatles was a cumulative process throughout the period 1968 to 1970, marked by rumours of a split and ambiguous comments by the Beatles
themselves regarding the future of the group. Although in September 1969 John Lennon privately informed the other Beatles that he was leaving the group, there
was no public acknowledgement of the break - up until Paul McCartney announced on 10 April 1970 he was leaving the Beatles.
</item 53>

<item 54>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 54>

<item 55>
Billy Joel
On December 11, 2008, Joel recorded his own rendition of "Christmas in Fallujah" during a concert at Acer Arena in Sydney and released it as a live single in
Australia only. It is the only official release of Joel performing "Christmas in Fallujah", as Cass Dillon sang on the 2007 studio recording and the handful of
times the song was played live in 2007. Joel sang the song throughout his December 2008 tour of Australia.
</item 55>

<item 56>
Lucy Kennedy
Kennedy grew up in Sandycove, Dublin, the middle child of three girls. Her father is John Kennedy who would later feature alongside his daughter as her pianist
on "The Lucy Kennedy Show".
</item 56>

<item 57>
Red Red Wine
``Red Red Wine ''is a song originally written, performed, and recorded by American singer Neil Diamond in 1967. It is included on Neil's second studio album,
Just for You. The lyrics are sung from the perspective of a person who finds that drinking red wine is the only way to forget his woes.
</item 57>

<item 58>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 58>

<item 59>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 59>

<item 60>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 60>

<item 61>
Angel (Sarah McLachlan song)
``Angel ''is a song by Canadian singer - songwriter Sarah McLachlan about the heroin overdose death of Jonathan Melvoin (1961 - 1996), the Smashing Pumpkins
touring keyboard player. as McLachlan explained on VH1 Storytellers. The song first appeared on Surfacing, the Canadian singer's 1997 album. It is sometimes
mistitled as`` In the Arms of an Angel'' or ``Arms of the Angel ''.
</item 61>

<item 62>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 62>

<item 63>
Suite: Judy Blue Eyes
``Suite: Judy Blue Eyes ''is a suite of short songs written by Stephen Stills and performed by Crosby, Stills & Nash (CSN). It appeared on the group's self -
titled debut album in 1969 and was released as a single, hitting # 21 on the Billboard Hot 100 pop singles chart. The song is ranked # 418 on Rolling Stone ′ s
list of the 500 Greatest Songs of All Time. In Canada,`` Suite: Judy Blue Eyes'' peaked at number 11.
</item 63>

<item 64>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 64>

<item 65>
Wilson Phillips
Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The
Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
</item 65>

<item 66>
Music Is My Life
Music Is My Life is the seventh studio album by Billy Preston, released in 1972. The album contains Preston's first number 1 single, "Will It Go Round in
Circles", and a cover of the Beatles' song "Blackbird". It is also the first of his albums to feature his future A&M Records label-mates the Brothers Johnson.
Another track, "God Loves You", was issued on a single as the B-side of "Slaughter", Preston's theme song for the 1972 film of the same name.
</item 66>

<item 67>
Warm Ways
"Warm Ways" is a song performed by British/American music group Fleetwood Mac. The song was written and performed by group keyboardist/vocalist Christine McVie.
In October 1975, "Warm Ways" was released as the lead single from the album entitled "Fleetwood Mac" in the United Kingdom. It was not released as a single in
the United States, where "Over My Head" was issued as the first single instead.
</item 67>

<item 68>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 68>

<item 69>
This Child
This Child is the second album by Susan Aglukark, released in 1995. The album was Susan's commercial breakthrough in Canada, spawning chart hits with "O Siem"
and "Hina Na Ho (Celebration)", and making Susan the first Inuk performer ever to have a Top 40 hit.
</item 69>

<item 70>
I Was Born to Love You (song)
``I Was Born to Love You ''Single by Freddie Mercury from the album Mr. Bad Guy B - side`` Stop All the Fighting'' Released 8 April 1985 Format 7 ''single
Recorded 1984 Musicland Studios, Munich Genre Pop rock, disco Length 3: 37 (7'' and album version) 7: 03 (12 ''extended version) Label CBS Songwriter (s)
Freddie Mercury Producer (s) Freddie Mercury and Reinhold Mack Freddie Mercury singles chronology ``Love Kills'' (1984)`` I Was Born to Love You ''(1985) ``Made
in Heaven'' (1985)`` Love Kills ''(1984) ``I Was Born to Love You'' (1985)`` Made in Heaven ''(1985)
</item 70>

<item 71>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 71>

<item 72>
Lennon–McCartney
Lennon -- McCartney was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980) and Paul McCartney (born 18 June
1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles selling over 600 million records,
tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which the vast majority were recorded by
the Beatles, forming the bulk of their catalogue.
</item 72>

<item 73>
He's Gonna Step on You Again
``He's Gonna Step On You Again ''(a.k.a.`` Step On'') is a song co-written by Christos Demetriou and performed by John Kongos in 1971.
</item 73>

<item 74>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 74>

<item 75>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 75>

<item 76>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 76>

<item 77>
Say Hello 2 Heaven
Cornell wrote ``Say Hello 2 Heaven ''as a tribute to his roommate, Mother Love Bone vocalist Andrew Wood, who at the time had recently died of a heroin
overdose.
</item 77>

<item 78>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 78>

<item 79>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 79>

<item 80>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 80>

<item 81>
Little Green (song)
"Little Green" is a song composed and performed by Joni Mitchell. It is the third track on her 1971 album "Blue".
</item 81>

<item 82>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 82>

<item 83>
You've Got to Hide Your Love Away
``You've Got to Hide Your Love Away ''is a song by English rock band the Beatles. It was written and sung by John Lennon (credited to Lennon -- McCartney) and
released on the album Help! in August 1965.
</item 83>

<item 84>
Hey Jude
``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey
Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure
incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song
shifts to a fade - out coda that lasts for more than four minutes.
</item 84>

<item 85>
Don't Wanna Fall in Love
``Do n't Wanna Fall in Love ''Single by Jane Child from the album Jane Child Released February 10, 1990 (USA) April 11, 1990 (UK) Format CD single Recorded 1988
- 1989 Genre R&B, synthpop, new jack swing Length 4: 07 Label Warner Bros. Songwriter (s) Jane Child Producer (s) Jane Child Jane Child singles chronology``
Welcome to the Real World'' (1990) ``Do n't Wanna Fall in Love ''(1990)`` Welcome to the Real World (reissue)'' (1990) ``Welcome to the Real World ''(1990)`` Do
n't Wanna Fall in Love'' (1990) ``Welcome to the Real World (reissue) ''(1990)
</item 85>

<item 86>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 86>

<item 87>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 87>

<item 88>
Pointless Nostalgic
Pointless Nostalgic is Jamie Cullum's second album but his first major release on a record label. It was released in 2002 through Candid Records. It was
recorded at Clowns Pocket Recording Studio, Bexley, Kent by Derek Nash who also co produced the CD.
</item 88>

<item 89>
Stuck in the Middle with You
``Stuck in the Middle ''was released on Stealers Wheel's 1972 eponymous debut album. Gerry Rafferty provided the lead vocals, with Joe Egan singing harmony. It
was produced by Jerry Leiber and Mike Stoller. Rafferty's lyrics are a dismissive tale of a music industry cocktail party written and performed as a pastiche of
Bob Dylan.
</item 89>

<item 90>
Grown Men Don't Cry
"Grown Men Don't Cry" is a song written by Tom Douglas and Steve Seskin and recorded by American country music artist Tim McGraw. It was released in April 2001
as the first single from McGraw's 2001 album "Set This Circus Down". The song reached number one on the US "Billboard" Hot Country Singles & Tracks (now Hot
Country Songs) chart and peaked at number 25 on the "Billboard" Hot 100.
</item 90>

<item 91>
Me and Julio Down by the Schoolyard
``Me and Julio Down by the Schoolyard ''is a song by American singer - songwriter Paul Simon. It was the second single from his second self - titled studio
album (1972), released on Columbia Records.
</item 91>

<item 92>
Tip of My Tongue
``Tip of My Tongue ''is a single by Tommy Quickly backed by The Remo Four. Written by Paul McCartney and attributed to the songwriting partnership of Lennon --
McCartney, it was one of their relatively few songs that were never officially released by the Beatles. Several takes of this song were apparently recorded on
26 November 1962 at EMI Studios, although George Martin was dissatisfied with the results. This session has yet to emerge on any of the Beatles bootlegs.
</item 92>

<item 93>
Tip of My Tongue
"Tip of My Tongue" is a single by Tommy Quickly backed by The Remo Four. Written by Paul McCartney and attributed to the songwriting partnership of
Lennon–McCartney, it was one of their relatively few songs that were never officially released by the Beatles. Several takes of this song were apparently
recorded on 26 November 1962 at EMI Studios, although George Martin was dissatisfied with the results. This session has yet to emerge on any of the Beatles
bootlegs.
</item 93>

<item 94>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 94>

<item 95>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 95>

<item 96>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 96>

<item 97>
Lennon–McCartney
Lennon -- McCartney (sometimes McCartney -- Lennon) was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980)
and Paul McCartney (born 18 June 1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles
selling over 600 million records, tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which
the vast majority were recorded by the Beatles, forming the bulk of their catalogue.
</item 97>

<item 98>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 98>

<item 99>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 99>

<item 100>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 100>
=== END ITEM id=54c4df9bd505caa3 ===
