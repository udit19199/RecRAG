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

=== ITEM id=02dfeb10ffea7ff1 ===
Gold sentences and facts:
Sentence 0: ``Somewhere Over the Rainbow ''Single by Ariana Grande Released June 6, 2017 (2017 - 06 - 06) Format Digital download Genre Pop Length 4: 32 Label Republic Producer (s) E.Y. Harburg Harold Arlen Ariana Grande singles chronology`` Heatstroke'' (2017) ``Somewhere Over the Rainbow ''(2017)`` No Tears Left to Cry'' (2018)
  Fact 0.0: 'Somewhere Over the Rainbow' is a single by Ariana Grande.
  Fact 0.1: 'Somewhere Over the Rainbow' was released on June 6, 2017.
  Fact 0.2: 'Somewhere Over the Rainbow' has the format of a digital download.
  Fact 0.3: 'Somewhere Over the Rainbow' has the genre pop.
  Fact 0.4: 'Somewhere Over the Rainbow' has a length of 4:32.
  Fact 0.5: 'Somewhere Over the Rainbow' was released under the label Republic.
  Fact 0.6: 'Somewhere Over the Rainbow' has the producers E.Y. Harburg and Harold Arlen.
  Fact 0.7: In Ariana Grande's singles chronology, 'Heatstroke' (2017) comes before 'Somewhere Over the Rainbow' (2017).
  Fact 0.8: In Ariana Grande's singles chronology, 'No Tears Left to Cry' (2018) comes after 'Somewhere Over the Rainbow' (2017).
Sentence 1: The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram. The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
  Fact 1.0: The music video for 'One Last Time' was filmed in early January 2015.
  Fact 1.1: The music video for 'One Last Time' stars Matt Bennett.
  Fact 1.2: Matt Bennett was Ariana Grande's co-star from the Nickelodeon sitcom Victorious.
  Fact 1.3: Max Landis confirmed that one of the voices of the news reporters at the beginning of the music video was actress Elizabeth Gillies.
  Fact 1.4: Elizabeth Gillies co-starred with Ariana Grande and Matt Bennett in Victorious.
  Fact 1.5: Elizabeth Gillies previously appeared in Ariana Grande's music video for her single 'Right There' (2013).
  Fact 1.6: Around the time of the music video, Max Landis revealed 'One Last Time' as Ariana Grande's next single after tweeting a message.
  Fact 1.7: Max Landis's tweet said: 'Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time.'
  Fact 1.8: The lyric video for 'One Last Time' was released on Ariana Grande's official Vevo on February 6, 2015.
  Fact 1.9: The lyric video for 'One Last Time' was released at the same time it was announced that the music video was finished.
  Fact 1.10: On February 12, 2015, three days before the release of the music video, Ariana Grande released a teaser of the music video via Instagram.
  Fact 1.11: The music video for 'One Last Time' was visually presented as found footage.
  Fact 1.12: The music video's found-footage style is similar to Max Landis's previous work Chronicle.
  Fact 1.13: The 'One Last Time' music video was released on Vevo on February 15, 2015.
  Fact 1.14: The 'One Last Time' music video surpassed 100 million views on June 8.
  Fact 1.15: The 'One Last Time' music video made 'Love Me Harder' Ariana Grande's sixth Vevo-certified music video.
  Fact 1.16: 'One Last Time' is Ariana Grande's sixth Vevo-certified music video, after 'Love Me Harder'.

Retrieved items:
<item 1>
One Last Time (Ariana Grande song)
The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on
February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
</item 1>

<item 2>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 2>

<item 3>
20th Century Boy
Although the lyrical content of a lot of Marc Bolan's songs is ambiguous, analysis of the multi track recordings of 20th Century Boy reveals the first line of
the song to be ``Friends say it's fine, friends say it's good / Everybody says it's just like Robin Hood, ''and not the often misquoted``... just like rock 'n'
roll.''
</item 3>

<item 4>
I'm Lovin' It (song)
``I'm Lovin 'It ''Single by Justin Timberlake from the album Live From London B - side`` Last Night'' Released November 20, 2003 (2003 - 11 - 20) Format Digital
download maxi single Recorded 2003 Length 3: 42 Label Jive Songwriter (s) Pusha T Pharrell Williams Stars Hollow Andreas Forberger Franco Tortora Producer (s)
The Neptunes Justin Timberlake singles chronology ``Señorita ''(2003)`` I'm Lovin' It'' (2003) ``Signs ''(2005)`` Señorita'' (2003) ``I'm Lovin 'It ''(2003)``
Signs'' (2005)
</item 4>

<item 5>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 5>

<item 6>
Last Day of Summer
Last Day of Summer is a 2009 drama-comedy film written, produced and directed by Vlad Yudin of The Vladar Company, featuring DJ Qualls, Nikki Reed, and William
Sadler.
</item 6>

<item 7>
Larry Norman
Larry David Norman (April 8, 1947 – February 24, 2008) was an American musician, singer, songwriter, record label owner, and record producer. He is considered
to be one of the pioneers of Christian rock music, and released more than 100 albums.
</item 7>

<item 8>
Under Your Spell Again
"Under Your Spell Again" is a song co-written and recorded by American country music artist Buck Owens. The song peaked at number 4 on the U.S. "Billboard" Hot
Country Singles chart.
</item 8>

<item 9>
Time Marches On (song)
``Time Marches On ''is a song written by Bobby Braddock, and recorded by American country music artist Tracy Lawrence. It was released in March 1996 as the
second single and title track from his album Time Marches On. It was the fifteenth chart single of his career. It spent three weeks at Number One on the
Billboard country charts in mid-1996, becoming the longest - lasting Number One hit of his career. It also received a Single of the Year nomination from the
Country Music Association in 1996, as well as a Song of the Year nomination for both 1996 and 1997.
</item 9>

<item 10>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 10>

<item 11>
One-Trick Pony (album)
One-Trick Pony, Paul Simon's fifth solo studio album, was released in 1980. It was Simon's first album for Warner Bros. Records, and his first new studio album
since 1975's "Still Crazy After All These Years." His back catalog from Columbia Records would also move to Warner Bros. as a result of his signing with the
label.
</item 11>

<item 12>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 12>

<item 13>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 13>

<item 14>
The Wiz (film)
Diana Ross as Dorothy Michael Jackson as Scarecrow Nipsey Russell as Tin Man Ted Ross as Cowardly Lion Richard Pryor as Herman Smith / The Wiz Lena Horne as
Glinda the Good Witch of the South Mabel King as Evillene / The Wicked Witch of the West Thelma Carpenter as Freida Winzer / Miss One Theresa Merritt as Shelby
Gale / Aunt Em Stanley Greene as Uncle Henry Clinton Jackson as Green Footman # 1 Johnny Brown as Aunt Em's Party
</item 14>

<item 15>
Una Mas
Una Mas, on the front cover titled "Una Mas (One More Time)", is a jazz album by trumpeter Kenny Dorham and his quintet, released in 1963 on Blue Note as BLP
4127 and BST 84127. The album would be the next-to-last studio session led by the trumpeter, since after 1964, he began to fade and disappear from the jazz
scenes. "Una Mas" features three compositions by Dorham himself and the jazz ballad "If Ever I Would Leave You", originally composed by Loewe/Lerner for the
musical "Camelot".
</item 15>

<item 16>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 16>

<item 17>
I Won't Let You Down (OK Go song)
``I Wo n't Let You Down ''is a single by American rock band OK Go that was released as a single in December 8, 2014 and is part of their album Hungry Ghosts.
The video for the song was released on October 27, 2014. Like many of the band's past videos, the video is a one shot take recorded in double time showing the
band members and several hundred dancers on personal transportation devices performing intricate choreographed routines while filmed by a camera on a multirotor
aerial drone.
</item 17>

<item 18>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 18>

<item 19>
Haven't Met You Yet
``Have n't Met You Yet ''is the first single from Canadian singer Michael Bublé's fourth album, Crazy Love, released on August 31, 2009. According to Bublé, the
single and its official music video are`` about everyone's dream of finding a relationship and love.'' Bublé co-wrote ``Have n't Met You Yet ''with Alan Chang
and Amy Foster - Gilles, and dedicated it to his then fiancée and now wife, Luisana Lopilato (who appears as his love interest in the music video).
</item 19>

<item 20>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 20>

<item 21>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 21>

<item 22>
Same Old Lang Syne
``Same Old Lang Syne ''is a song written and sung by Dan Fogelberg released as a single in 1980. It was also included on his 1981 album The Innocent Age. The
song is an autobiographical narrative ballad told in the first person and tells the story of two long - ago romantic interests meeting by chance in a grocery
store on Christmas Eve. The song peaked at # 9 on the Billboard Hot 100 Chart and is now frequently played during the holiday season and alongside traditional
Christmas songs.
</item 22>

<item 23>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 23>

<item 24>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 24>

<item 25>
Wake Me When It's Over (Willie Nelson song)
``Wake Me When It's Over ''is a song written by country music singer Willie Nelson. After being signed as a recording artist to Liberty Records in 1961, the
song was recorded during his second session with the label in September 1961 at Radio Recorders. Selected as the A-side of one of the promotional singles, the
song failed to chart.
</item 25>

<item 26>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 26>

<item 27>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 27>

<item 28>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 28>

<item 29>
Both Sides, Now
``Both Sides, Now ''is a song by Joni Mitchell, and one of her best - known songs. First recorded by Judy Collins in 1967, Collins' version was a top - ten hit
on the U.S. singles chart during the fall of 1968. It subsequently appeared on Mitchell's 1969 album Clouds. Mitchell re-recorded the song in a lush,
orchestrated fashion for her 2000 album Both Sides Now. In April 2000, Mitchell sang the song with a 70 - piece orchestra at the end of an all - star
celebration for her at the Hammerstein Ballroom in New York City.
</item 29>

<item 30>
Eyal Golan
Eyal Golan (; born Eyal Biton on April 12, 1971) is an Israeli singer who sings in the Mizrahi style and considered one of the most successful singers of this
genre in Israel. Eyal Golan reported the highest income of all singers in Israel in 2011.
</item 30>

<item 31>
Remember When: The Anthology
Remember When: The Anthology is a DVD featuring a collection of live performances by Harry Chapin. It features commentary by his children Joshua and Jennifer,
as well as his widow Sandy in between some performances. There are eleven performances by Harry, and one by his daughter, Jennifer (I Wonder What Would Happen
to This World).
</item 31>

<item 32>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 32>

<item 33>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 33>

<item 34>
Everything Will Be OK
Everything Will Be OK is a 2006 animated short film by Don Hertzfeldt. It is the first chapter of a three-part story about a man named Bill. Hertzfeldt released
the second film in the series, titled "I Am So Proud of You", in 2008. The final chapter, "It's Such a Beautiful Day," was released in 2011. The entire
three-part story was then edited together and released as a seamless feature film in 2012, also titled "It's Such a Beautiful Day."
</item 34>

<item 35>
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 35>

<item 36>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 36>

<item 37>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 37>

<item 38>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 38>

<item 39>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 39>

<item 40>
Over the Rainbow
``Somewhere Over the Rainbow ''Single by Ariana Grande Released June 6, 2017 (2017 - 06 - 06) Format Digital download Genre Pop Length 4: 32 Label Republic
Producer (s) E.Y. Harburg Harold Arlen Ariana Grande singles chronology`` Heatstroke'' (2017) ``Somewhere Over the Rainbow ''(2017)`` No Tears Left to Cry''
(2018)
</item 40>

<item 41>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 41>

<item 42>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 42>

<item 43>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 43>

<item 44>
She'll Leave You with a Smile
"She'll Leave You with a Smile" is a song written by Odie Blackmon and Jay Knowles, and recorded by American country music artist George Strait. It was released
in September 2002 as the third and last single from his album "The Road Less Traveled". It was his 38th Number One hit on the "Billboard" Hot Country Singles &
Tracks (now Hot Country Songs) charts. It became his 50th number 1 single (on combined charts) in December 2002. It was also a hit on the Hot 100, peaking at
number 23 and becoming Strait's most successful crossover single to date.
</item 44>

<item 45>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 45>

<item 46>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 46>

<item 47>
When I Could Come Home to You
"When I Could Come Home to You" is a song co-written and recorded by American country music artist Steve Wariner. It was released in October 1989 as the third
single from the album "I Got Dreams". The song reached #5 on the "Billboard" Hot Country Singles chart. Wariner wrote the song with Roger Murrah.
</item 47>

<item 48>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 48>

<item 49>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 49>

<item 50>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 50>

<item 51>
List of Once Upon a Time characters
As the season progresses, Rumple's quest to reunite with her seems hopeless, until the series finale ``Leaving Storybrooke '', in which he sacrifices his heart
to save the Captain Hook from the Wish Realm. Upon his death, Belle appears to him on Mount Olympus in her signature golden dress. The two embrace and dance
together.
</item 51>

<item 52>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 52>

<item 53>
Rain Is a Good Thing
"Rain Is a Good Thing" is a song co-written and recorded by American country music artist Luke Bryan. It was released in January 2010 as the second single from
his 2009 album "Doin' My Thing". The song became Bryan's first number one hit on the US "Billboard" Hot Country Songs chart for the weeks of July 24 and 31,
2010. Bryan wrote this song with Dallas Davidson.
</item 53>

<item 54>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 54>

<item 55>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 55>

<item 56>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 56>

<item 57>
Turn Around (5, 4, 3, 2, 1)
"Turn Around (5, 4, 3, 2, 1)" is a song by American rapper Flo Rida from his third studio album, "Only One Flo (Part 1)". It was released as the second single
on 8 November 2010 in the United States. The song contains samples of "Din Daa Daa" by German dance singer George Kranz, and "Oh Yeah" by Swiss electronica band
Yello. It debuted at number 98 on the "Billboard" Hot 100 and was featured prominently in the closing credits of "The Hangover Part II". It was the second such
use of a Flo Rida song in the closing credits of a film from "The Hangover" franchise—the first was "Right Round", which also featured DJ Frank E and was used
in the closing credits of "The Hangover".
</item 57>

<item 58>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 58>

<item 59>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 59>

<item 60>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 60>

<item 61>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 61>

<item 62>
The Last Song
At seventeen, Veronica ``Ronnie ''Miller (Miley Cyrus) remains as rebellious as she was the day her parents divorced and her father moved to North Carolina
three years prior. Once a classical piano child prodigy under the tutelage of her father, Steve Miller (Greg Kinnear), Ronnie now ignores the instrument and has
not spoken with her father since he left. While Juilliard School has been interested in her since she was young, Ronnie refuses to attend.
</item 62>

<item 63>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 63>

<item 64>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 64>

<item 65>
Red Red Wine
``Red Red Wine ''is a song originally written, performed, and recorded by American singer Neil Diamond in 1967. It is included on Neil's second studio album,
Just for You. The lyrics are sung from the perspective of a person who finds that drinking red wine is the only way to forget his woes.
</item 65>

<item 66>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 66>

<item 67>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 67>

<item 68>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 68>

<item 69>
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 69>

<item 70>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 70>

<item 71>
I Think I Love You
``I Think I Love You ''is a song composed by songwriter Tony Romeo in 1970. It was released as the debut single by The Partridge Family pop group, featuring
David Cassidy on lead vocals and Shirley Jones on background vocals. The Partridge Family version was a number - one hit on the Billboard Hot 100 in November
1970. The alternative rock band Voice of the Beehive scored a hit cover version of their own in 1991. There have also been many other cover versions of this
song, most notably, Perry Como, Kaci, Katie Cassidy, Paul Westerberg, Constantine Maroulis, and the new In Search of the Partridge Family cast on VH1.
</item 71>

<item 72>
Hello Tomorrow (album)
Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself
provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a
Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
</item 72>

<item 73>
Groovy Little Summer Song
"Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from
his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
</item 73>

<item 74>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 74>

<item 75>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 75>

<item 76>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 76>

<item 77>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 77>

<item 78>
Brown Eyed Girl
"Brown Eyed Girl" is a song by Northern Irish singer and songwriter Van Morrison. Written by Morrison and recorded in March 1967 for Bang Records owner and
producer Bert Berns, it was released as a single in June 1967 on the Bang label, peaking at number 10 on the "Billboard" Hot 100. It featured the Sweet
Inspirations singing back-up vocals and is considered to be Van Morrison's signature song. "Brown Eyed Girl" has remained a staple on classic rock radio, and
has been covered by hundreds of bands over the decades.
</item 78>

<item 79>
Holding Out for a Hero
Japanese singer Miki Asakura recorded the song in Japanese as ヒーロー HOLDING OUT FOR A HERO in 1984. Elizabeth Daily recorded the song as the series theme song to
the TV series Cover Up. Jennifer Saunders recorded the song for the 2004 film Shrek 2. It was also featured on the associated soundtrack. Frou Frou also
recorded an alternatively tuned version of the song for Shrek 2 which appears during the film credits and in the soundtrack. American Post-Hardcore band Emery
also did a cover for the 2005 Fearless Records compilation Punk Goes 80's. Ella Mae Bowen recorded a country version of the song which appeared on the
soundtrack to the 2011 remake of Footloose.
</item 79>

<item 80>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 80>

<item 81>
Arthur's Theme (Best That You Can Do)
``Arthur's Theme (Best That You Can Do) ''is a song performed and co-written by American singer - songwriter Christopher Cross, which was the main theme for the
1981 film Arthur starring Dudley Moore and Liza Minnelli. The song won the Oscar for Best Original Song in 1982. In the US, it reached number one on the
Billboard Hot 100 and on the Hot Adult Contemporary charts during October 1981, remaining at the top on the Hot 100 for three consecutive weeks. Overseas, it
also went to number one on the VG - lista chart in Norway, and was a top ten hit in several other countries. The song became the second and last American number
one hit by Christopher Cross. It was included as a bonus track only on the CD & Cassette versions of his second album Another Page, released in 1983.
</item 81>

<item 82>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 82>

<item 83>
The Prince of Egypt
Ofra Haza as Yocheved, the mother of Miriam and Aaron and birth mother of Moses. She also sang her character's number, ``Deliver Us '', in seventeen other
languages for the film's dubbing)
</item 83>

<item 84>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 84>

<item 85>
Near the Rainbow's End
Near the Rainbow's End is a 1930 American western directed by J. P. McGowan for Tiffany Productions. The film stars Bob Steele in his talking picture debut as a
singing cowboy, Lafe McKee and Al Ferguson and was commercially released in the United States on 10 June 1930.
</item 85>

<item 86>
The Last of the Mohicans (soundtrack)
Director Michael Mann initially asked Trevor Jones to provide an electronic score for the film, but late in the game, it was decided an orchestral score would
be more appropriate for this historic epic. Jones hurried to re-fashion the score for orchestra in the limited time left, while the constant re-cutting of the
film meant music cues sometimes had to be rewritten several times to keep up with the new timings.
</item 86>

<item 87>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 87>

<item 88>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 88>

<item 89>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 89>

<item 90>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 90>

<item 91>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 91>

<item 92>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 92>

<item 93>
I'll Be Over You
``I'll Be Over You ''is a hit single by the American rock band Toto. Released as the lead single from their 1986 album, Fahrenheit, the song reached number
eleven on the Billboard Hot 100 chart in 1986. Lead vocals were sung by guitarist Steve Lukather, who co-wrote the song with hit songwriter Randy Goodrum (one
of several collaborations between the two). Guest musician Michael McDonald provided the vocal counterpoint on the recording.
</item 93>

<item 94>
2 of One
2 of One is a video album by the American thrash metal band Metallica. It was released on June 6, 1989, through Elektra Entertainment and features two versions
of the group's first music video "One", from its fourth studio album "...And Justice for All". The music video was directed by Bill Pope and Michael Salomon and
was filmed in Los Angeles, California.
</item 94>

<item 95>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 95>

<item 96>
Carry On Wayward Son
``Carry On Wayward Son ''Single by Kansas from the album Leftoverture B - side`` Questions of My Childhood'' Released November 19, 1976 Recorded December 1975
Genre Progressive rock, hard rock Length 5: 26 (album version), 3: 26 (single edit) Label Kirshner Songwriter (s) Kerry Livgren Producer (s) Jeff Glixman,
Kansas Kansas singles chronology ``It Takes a Woman's Love (To Make a Man) ''(1976)`` Carry On Wayward Son'' (1976) ``What's on My Mind ''(1976)`` It Takes a
Woman's Love (To Make a Man)'' (1976) ``Carry On Wayward Son ''(1976)`` What's on My Mind'' (1976)
</item 96>

<item 97>
The Last Song
Kelly Preston as Kim Miller, Ronnie and Jonah's mother who raised her children in New York City after her divorce.
</item 97>

<item 98>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 98>

<item 99>
Last Summer in the Hamptons
Last Summer in the Hamptons is a 1995 ensemble comedy-drama film directed by Henry Jaglom and released by Rainbow Releasing and Live Entertainment.
</item 99>

<item 100>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 100>
=== END ITEM id=02dfeb10ffea7ff1 ===

=== ITEM id=a743469f34a8f248 ===
Gold sentences and facts:
Sentence 0: Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
  Fact 0.0: Major Alfred Charles Leopold (Leo) Bennett, MBE, was born at West Norwood in London on 31 December 1914.
  Fact 0.1: Major Alfred Charles Leopold (Leo) Bennett, MBE, died at Thames Ditton, Surrey, on 24 September 1971.
  Fact 0.2: Leo Bennett was a first-class cricketer.
  Fact 0.3: Leo Bennett played for Northamptonshire for three seasons after the Second World War.
Sentence 1: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river, it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
  Fact 1.0: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England.
  Fact 1.1: Apart from a large inhabited island in the river, Thames Ditton lies on the southern bank.
  Fact 1.2: Thames Ditton is centred 12.2 miles (19.6 km) southwest of Charing Cross in central London.
  Fact 1.3: Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics.
  Fact 1.4: Thames Ditton's clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas.
  Fact 1.5: Thames Ditton's riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames.
  Fact 1.6: Thames Ditton's most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.

Retrieved items:
<item 1>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 1>

<item 2>
Dartford Crossing
The Dartford-Thurrock River Crossing, commonly known as the Dartford Crossing and until 1991 the Dartford Tunnel, is a major road crossing of the River Thames
in England, carrying the A282 road between Dartford in Kent in the south and Thurrock in Essex in the north. It consists of two bored tunnels and the
cable-stayed Queen Elizabeth II Bridge. The only fixed road crossing of the Thames east of Greater London, it is the busiest estuarial crossing in the United
Kingdom, with an average daily use of over 130,000 vehicles. It opened in stages: the west tunnel in 1963, the east tunnel in 1980 and the bridge in 1991. The
crossing, although not officially designated a motorway, is considered part of the M25 motorway's route, using the tunnels northbound and bridge southbound.
Described as one of the most important road crossings in Britain, it suffers from heavy traffic and congestion.
</item 2>

<item 3>
Thames Ditton
Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river,
it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within
the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is
surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of
Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
</item 3>

<item 4>
Leo Bennett
Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was
a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
</item 4>

<item 5>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 5>

<item 6>
Blackfriars Railway Bridge
Blackfriars Railway Bridge is a railway bridge crossing the River Thames in London, between Blackfriars Bridge and the Millennium Bridge.
</item 6>

<item 7>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 7>

<item 8>
1928 Thames flood
The 1928 Thames flood was a disastrous flood of the River Thames that affected much of riverside London on 7 January 1928, as well as places further downriver.
Fourteen people died and thousands were made homeless when flood waters poured over the top of the Thames Embankment and part of the Chelsea Embankment
collapsed. It was the last major flood to affect central London, and, along with the disastrous North Sea flood of 1953, helped lead to the implementation of
new flood-control measures that culminated in the construction of the Thames Barrier in the 1970s.
</item 8>

<item 9>
Appleford-on-Thames
Appleford-on-Thames is a village and civil parish on the south bank of the River Thames about north of Didcot, Oxfordshire. It was part of Berkshire until the
1974 local government boundary changes. The 2011 Census recorded the parish's population as 350.
</item 9>

<item 10>
Buckingham
Buckingham and the surrounding area has been settled for some time with evidence of Roman settlement found in several sites close the River Great Ouse,
including a temple south of the A421 at Bourton Grounds which was excavated in the 1960s and dated to the 3rd century AD. A possible Roman building was
identified at Castle Fields in the 19th century. Pottery, kiln furniture and areas of burning found at Buckingham industrial estate suggest the site of some
early Roman pottery kilns here.
</item 10>
=== END ITEM id=a743469f34a8f248 ===
