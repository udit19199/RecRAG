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

=== ITEM id=2b0f37d7ded526f7 ===
Gold sentences and facts:
Sentence 0: "One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha, Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
  Fact 0.0: "One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything".
  Fact 0.1: "One Last Time" was written by David Guetta, Savan Kotecha, Giorgio Tuinfort, Rami Yacoub, and Carl Falk.
  Fact 0.2: "One Last Time" was produced by Rami Yacoub and Carl Falk.
  Fact 0.3: Giorgio Tuinfort served as a co-producer of "One Last Time".
  Fact 0.4: Ilya served as a co-producer of "One Last Time".
  Fact 0.5: Ilya served as vocal producer of "One Last Time".
  Fact 0.6: "One Last Time" was first released on the iTunes Store on August 22, 2014.
  Fact 0.7: "One Last Time" was released as the second promotional single from the album.
  Fact 0.8: On February 10, 2015, "One Last Time" was sent to contemporary hit radio.
  Fact 0.9: "One Last Time" was the fifth and final single from the album.
  Fact 0.10: A French version of "One Last Time" featuring French singer Kendji Girac, titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland.
  Fact 0.11: The French version is included on the deluxe version of Girac's debut studio album "Kendji" (2015).
  Fact 0.12: An Italian version of "One Last Time" featuring Italian rapper Fedez was released on May 26, 2015.
  Fact 0.13: The Italian version was released only in Italy.
Sentence 1: The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram. The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
  Fact 1.0: The music video for "One Last Time" was filmed in early January 2015.
  Fact 1.1: The music video stars Matt Bennett.
  Fact 1.2: Matt Bennett was Grande's co-star from the Nickelodeon sitcom Victorious.
  Fact 1.3: Max Landis confirmed that one of the voices of the news reporters at the beginning of the video was actress Elizabeth Gillies.
  Fact 1.4: Elizabeth Gillies co-starred in Victorious with Grande and Bennett.
  Fact 1.5: Elizabeth Gillies previously appeared in Grande's music video for her single "Right There" (2013).
  Fact 1.6: Around that time, Max Landis revealed "One Last Time" as Grande's next single after tweeting about the comet Eurydice.
  Fact 1.7: The lyric video for "One Last Time" was released on Grande's official Vevo on February 6, 2015.
  Fact 1.8: The lyric video was released at the same time it was announced that the music video was finished.
  Fact 1.9: On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram.
  Fact 1.10: The music video was visually presented as found footage.
  Fact 1.11: The music video is similar to Landis' previous work Chronicle.
  Fact 1.12: The music video was released on February 15, 2015 on Vevo.
  Fact 1.13: The music video surpassed 100 million views on June 8.
  Fact 1.14: The music video made "One Last Time" Grande's sixth Vevo-certified music video.
  Fact 1.15: "Love Me Harder" was Grande's Vevo-certified music video before "One Last Time".

Retrieved items:
<item 1>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 1>

<item 2>
Una Mas
Una Mas, on the front cover titled "Una Mas (One More Time)", is a jazz album by trumpeter Kenny Dorham and his quintet, released in 1963 on Blue Note as BLP
4127 and BST 84127. The album would be the next-to-last studio session led by the trumpeter, since after 1964, he began to fade and disappear from the jazz
scenes. "Una Mas" features three compositions by Dorham himself and the jazz ballad "If Ever I Would Leave You", originally composed by Loewe/Lerner for the
musical "Camelot".
</item 2>

<item 3>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 3>

<item 4>
Madonna (entertainer)
Madonna's emergence occurred during the advent of MTV; Chris Nelson from The New York Times spoke of pop artists like Madonna saying, "MTV, with its almost
exclusively lip-synched videos, ushered in an era in which average music fans might happily spend hours a day, every day, watching singers just mouth the
words." The symbiotic relationship between the music video and lip-syncing led to a desire for the spectacle and imagery of the music video to be transferred to
live stage shows. He added, "Artists like Madonna and Janet Jackson set new standards for showmanship, with concerts that included not only elaborate costumes
and precision-timed pyrotechnics but also highly athletic dancing. These effects came at the expense of live singing." Thor Christensen of The Dallas Morning
News commented that while Madonna earned a reputation for lip-syncing during her 1990 Blond Ambition World Tour, she has subsequently reorganized her
performances by "stay[ing] mostly still during her toughest singing parts and [leaves] the dance routines to her backup troupe ... [r]ather than try to croon
and dance up a storm at the same time."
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
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 6>

<item 7>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 7>

<item 8>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 8>

<item 9>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 9>

<item 10>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 10>

<item 11>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 11>

<item 12>
Madonna (entertainer)
Madonna was criticized for her performance of "Like a Virgin" at the first 1984 MTV Video Music Awards (VMA). She appeared on stage atop a giant wedding cake,
wearing a wedding dress and white gloves. The performance is noted by MTV as an iconic moment in VMA history. In later years, Madonna commented that she was
terrified of the performance. The next hit was "Material Girl" promoted by her video, a mimicry of Marilyn Monroe's performance of the song "Diamonds Are a
Girl's Best Friend" from the 1953 film Gentlemen Prefer Blondes. While filming this video, Madonna started dating actor Sean Penn. They married on her birthday
in 1985. Like a Virgin was certified diamond by the Recording Industry Association of America and sold more than 25 million copies worldwide. In February 1984,
according to the film director Sir Richard Attenborough, Madonna auditioned at the Royale Theatre on Broadway for a dance role in his movie version of A Chorus
Line using her birth-name of Ciccone, but he rejected her.
</item 12>

<item 13>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 13>

<item 14>
2 of One
2 of One is a video album by the American thrash metal band Metallica. It was released on June 6, 1989, through Elektra Entertainment and features two versions
of the group's first music video "One", from its fourth studio album "...And Justice for All". The music video was directed by Bill Pope and Michael Salomon and
was filmed in Los Angeles, California.
</item 14>

<item 15>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 15>

<item 16>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 16>

<item 17>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 17>

<item 18>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 18>

<item 19>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 19>

<item 20>
The X Factor (British series 7)
For their qualifying song, and their first as a group, at judges' houses, One Direction sang an acoustic version of ``Torn ''. In week 1 of the live shows, they
performed`` Viva la Vida'' and were safe for the week. Week 2 was ``Musical Heroes ''and One Direction sang`` My Life Would Suck Without You'', which received
positive comments from the judges; Minogue called them ``five heartthrobs ''and praised their performance, Cole called them`` cute'', and Cowell said ``You are
the most exciting pop band in the country right now. ''They sang`` Nobody Knows'' in week 3 and ``Total Eclipse of the Heart ''in week 4. In week 4, girl band
Belle Amie were eliminated, leaving One Direction as Cowell's last remaining act. They sang`` Kids in America'' in week 5, ``Something About the Way You Look
Tonight ''in week 6, and`` All You Need Is Love'' in week 7. They were safe each week, never once being in the bottom two.
</item 20>

<item 21>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 21>

<item 22>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 22>

<item 23>
Alexander the Last
Alexander the Last is a 2009 American drama film directed by Joe Swanberg. The film is a drama about a married actress and her sister.
</item 23>

<item 24>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 24>

<item 25>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 25>

<item 26>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 26>

<item 27>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 27>

<item 28>
I Won't Let You Down (OK Go song)
``I Wo n't Let You Down ''is a single by American rock band OK Go that was released as a single in December 8, 2014 and is part of their album Hungry Ghosts.
The video for the song was released on October 27, 2014. Like many of the band's past videos, the video is a one shot take recorded in double time showing the
band members and several hundred dancers on personal transportation devices performing intricate choreographed routines while filmed by a camera on a multirotor
aerial drone.
</item 28>

<item 29>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 29>

<item 30>
The Last of the Mohicans (soundtrack)
Director Michael Mann initially asked Trevor Jones to provide an electronic score for the film, but late in the game, it was decided an orchestral score would
be more appropriate for this historic epic. Jones hurried to re-fashion the score for orchestra in the limited time left, while the constant re-cutting of the
film meant music cues sometimes had to be rewritten several times to keep up with the new timings.
</item 30>

<item 31>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 31>

<item 32>
I'm Lovin' It (song)
``I'm Lovin 'It ''Single by Justin Timberlake from the album Live From London B - side`` Last Night'' Released November 20, 2003 (2003 - 11 - 20) Format Digital
download maxi single Recorded 2003 Length 3: 42 Label Jive Songwriter (s) Pusha T Pharrell Williams Stars Hollow Andreas Forberger Franco Tortora Producer (s)
The Neptunes Justin Timberlake singles chronology ``Señorita ''(2003)`` I'm Lovin' It'' (2003) ``Signs ''(2005)`` Señorita'' (2003) ``I'm Lovin 'It ''(2003)``
Signs'' (2005)
</item 32>

<item 33>
The Last Savage
The Last Savage is an opera in three acts by composer Gian Carlo Menotti. Menotti wrote his own libretto, originally in the Italian language ("L'ultimo
selvaggio"). The opera was translated into French ("Le dernier sauvage") by Jean-Pierre Marty for the work's first (private) performance at the Opéra-Comique in
Paris on 21 October 1963, followed the next day by the public premiere. George Mead translated the work into English for the opera's American premiere at the
Metropolitan Opera the following year.
</item 33>

<item 34>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 34>

<item 35>
One Last Time (Ariana Grande song)
The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on
February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
</item 35>

<item 36>
Remember When: The Anthology
Remember When: The Anthology is a DVD featuring a collection of live performances by Harry Chapin. It features commentary by his children Joshua and Jennifer,
as well as his widow Sandy in between some performances. There are eleven performances by Harry, and one by his daughter, Jennifer (I Wonder What Would Happen
to This World).
</item 36>

<item 37>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 37>

<item 38>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 38>

<item 39>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 39>

<item 40>
Brock Zeman
Brock Zeman is a singer-songwriter from the Ottawa Valley based in Carleton Place, Ontario, Canada. He has released twelve albums and a live DVD/digital audio
release called The Pinball Sessions. He is known as a prolific performer having given more than two hundred live performances across North America every year
for the last decade.
</item 40>

<item 41>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 41>

<item 42>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 42>

<item 43>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 43>

<item 44>
Madonna (entertainer)
To allow for greater movement while dancing and singing, Madonna was one of the earliest adopters of hands-free radio-frequency headset microphones, with the
headset fastened over the ears or the top of the head, and the microphone capsule on a boom arm that extended to the mouth. Because of her prominent usage, the
microphone design came to be known as the "Madonna mic". Metz noted that Madonna represents a paradox as she is often perceived as living her whole life as a
performance. While her big-screen performances are panned, her live performances are critical successes. Madonna was the first artist to have her concert tours
as reenactment of her music videos. Author Elin Diamond explained that reciprocally, the fact that images from Madonna's videos can be recreated in a live
setting enhances the realism of the original videos. Thus her live performances have become the means by which mediatized representations are naturalized.
Taraborrelli said that encompassing multimedia, latest technology and sound systems, Madonna's concerts and live performances are deemed as "extravagant show
piece, a walking art show."
</item 44>

<item 45>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 45>

<item 46>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 46>

<item 47>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 47>

<item 48>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 48>

<item 49>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 49>

<item 50>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 50>
=== END ITEM id=2b0f37d7ded526f7 ===

=== ITEM id=637d6e89f4a62e12 ===
Gold sentences and facts:
Sentence 0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 0.0: Belgrade, also known as Belgrade with Boris Malagurski, is a 2013 Serbian documentary film.
  Fact 0.1: The film Belgrade was directed by Boris Malagurski.
  Fact 0.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 0.3: The film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 0.4: The film Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 1: Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum 25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a decade after his death.
  Fact 1.0: Tito was interred in a mausoleum in Belgrade.
  Fact 1.1: The mausoleum forms part of a memorial complex in the grounds of the Museum of Yugoslav History.
  Fact 1.2: The Museum of Yugoslav History was formerly called 'Museum 25 May' and 'Museum of the Revolution'.
  Fact 1.3: The actual mausoleum is called House of Flowers (Kuća Cveća).
  Fact 1.4: Numerous people visit the House of Flowers as a shrine to 'better times'.
  Fact 1.5: The museum keeps the gifts Tito received during his presidency.
  Fact 1.6: The museum's collection also includes original prints of Los Caprichos by Francisco Goya, and many others.
  Fact 1.7: The Government of Serbia has planned to merge the Museum of Yugoslav History into the Museum of the History of Serbia.
  Fact 1.8: At the time of Tito's death, speculation began about whether his successors could continue to hold Yugoslavia together.
  Fact 1.9: Ethnic divisions and conflict grew after Tito's death.
  Fact 1.10: Ethnic divisions and conflict eventually erupted in a series of Yugoslav wars a decade after Tito's death.
Sentence 2: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 2.0: Media in Pristina have followed all elections held in Kosova.
  Fact 2.1: A great impact was noted in the Kosova local elections of 2013.
  Fact 2.2: Media dedicated most of their time in the Kosova local elections of 2013 to political debates, advertisements and political party programs.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 3.5: Serbian is a recognized minority language in Croatia.
  Fact 3.6: Serbian is a recognized minority language in North Macedonia.
  Fact 3.7: Serbian is a recognized minority language in Romania.
  Fact 3.8: Serbian is a recognized minority language in Hungary.
  Fact 3.9: Serbian is a recognized minority language in Slovakia.
  Fact 3.10: Serbian is a recognized minority language in the Czech Republic.

Retrieved items:
<item 1>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 1>

<item 2>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 2>

<item 3>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 3>

<item 4>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 4>

<item 5>
Beto Rockfeller
"Beto Rockfeller" is often mentioned as a turning point for the telenovela format in Brazil. It abandoned the melodramatic, artificial tone of previous shows
for a more naturalistic approach, with the presence of a morally ambiguous protagonist and the use of colloquial language; characters would often mention actual
news and gossips of the time. It also was the first telenovela to use contemporary pop hit songs in its soundtrack, rather than purely orchestral music.
</item 5>

<item 6>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 6>

<item 7>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 7>

<item 8>
Indonesian language
Indonesian functions as a symbol of national identity and pride, and is a unifying language among the diverse Indonesian ethnic groups. It also serves as a
vehicle of communication among the Indonesian provinces and different regional cultures in Indonesia. The language is used as the national official language,
the language of education, communication, transaction and trade documentation, the development of national culture, science, technology, and mass media in
Indonesia.
</item 8>

<item 9>
The Motorcycle Diaries (film)
During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a
better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they
encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist
beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the
couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
</item 9>

<item 10>
Mortu Nega
Mortu Nega (English: "Death Denied" or "Those Whom Death Refused") is a 1988 historic film by Flora Gomes, a director from Guinea-Bissau. "Mortu Nega" was
Gomes' first feature-length film. This is the first docufiction, more precisely the first ethnofiction, from his country that shows, in an expressive and
touching way, the experiences of the Guinea-Bissau War of Independence. This film blends contemporary history with mythology, in this case African mythology.
"Mortu Nega" was the first film produced in independent Guinea-Bissau. Its world premiere was at the Venice Film Festival on August 29, 1988.
</item 10>

<item 11>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 11>

<item 12>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 12>

<item 13>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 13>

<item 14>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 14>

<item 15>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 15>

<item 16>
Beijing dialect
The Beijing dialect (simplified Chinese: 北京话; traditional Chinese: 北京話; pinyin: Běijīnghuà), also known as Pekingese, is the prestige dialect of Mandarin spoken
in the urban area of Beijing, China. It is the phonological basis of Standard Chinese, which is the official language in the People's Republic of China and
Republic of China and one of the official languages in Singapore.
</item 16>

<item 17>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 17>

<item 18>
Montevideo
In Montevideo, as throughout the Rio de Plata region, the most popular forms of music are tango, milonga and vals criollo. Many notable songs originated in
Montevideo including "El Tango supremo", La Cumparsita", La Milonga", "La Puñalada" and "Desde el Alma", composed by notable Montevideo musicians such as
Gerardo Matos Rodríguez, Pintín Castellanos and Rosita Melo. Tango is deeply ingrained in the cultural life of the city and is the theme for many of the bars
and restaurants in the city. Fun Fun' Bar, established in 1935, is one of the most important places for tango in Uruguay as is El Farolito, located in the old
part of the city and Joventango, Café Las Musas, Garufa and Vieja Viola. The city is also home to the Montevideo Jazz Festival and has the Bancaria Jazz Club
bar catering for jazz enthusiasts.
</item 18>

<item 19>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 19>

<item 20>
Guilty of Treason
Guilty of Treason is a 1950 American drama film directed by Felix E. Feist and starring Charles Bickford, Bonita Granville and Paul Kelly. Also known by the
alternative title Treason, it is an anti-communist and anti-Soviet film about the story of József Mindszenty, a Roman Catholic cardinal from Hungary. Mindszenty
spoke out against the Nazi occupation of his country during World War II, as well as the later Communist regime. Because of his opposition to the Soviet regime,
Mindszenty was arrested and tortured. After his release, he took refuge in the US Embassy in Budapest for many years, maintaining his support for the Hungarians
who wanted an end to the Russian occupation.
</item 20>

<item 21>
Bogotá
Bogotá (/ ˈboʊɡətɑː /, / ˌbɒɡəˈtɑː /, / ˌboʊ - /; Spanish pronunciation: (boɣoˈta) (listen)), officially Bogotá, Distrito Capital, abbreviated Bogotá, D.C., and
formerly known as Santafé de Bogotá between 1991 and 2000, is the capital and largest city of Colombia, administered as the Capital District, although often
thought of as part of Cundinamarca. Bogotá is a territorial entity of the first order, with the same administrative status as the departments of Colombia. It is
the political, economic, administrative, industrial, artistic, cultural, and sports center of the country.
</item 21>

<item 22>
Israel
Israel has two official languages, Hebrew and Arabic. Hebrew is the primary language of the state and is spoken everyday by the majority of the population, and
Arabic is spoken by the Arab minority and Hebrew is taught in Arab schools. English was an official language during the Mandate period; it lost this status
after the creation of Israel, but retains a role comparable to that of an official language, as may be seen in road signs and official documents. Many Israelis
communicate reasonably well in English, as many television programs are broadcast in English with subtitles and the language is taught from the early grades in
elementary school. In addition, Israeli universities offer courses in the English language on various subjects. As a country of immigrants, many languages can
be heard on the streets. Due to mass immigration from the former Soviet Union and Ethiopia (some 130,000 Ethiopian Jews live in Israel), Russian and Amharic are
widely spoken. More than one million Russian-speaking immigrants arrived in Israel from the former Soviet Union states between 1990 and 2004. French is spoken
by around 700,000 Israelis, mostly originating from France and North Africa (see Maghrebi Jews).
</item 22>

<item 23>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 23>

<item 24>
The White Suit
The White Suit () is a 1999 Serbian language film directed by Lazar Ristovski. It was a co-production between the United Kingdom and Federal Republic of
Yugoslavia. It was Yugoslavia's official Best Foreign Language Film submission at the 72nd Academy Awards, but did not manage to receive a nomination.
</item 24>

<item 25>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 25>

<item 26>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 26>

<item 27>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 27>

<item 28>
Togo
Togo (), officially the Togolese Republic (), is a country in West Africa bordered by Ghana to the west, Benin to the east and Burkina Faso to the north. The
sovereign state extends south to the Gulf of Guinea, where its capital Lomé is located. Togo covers , making it one of the smallest countries in Africa, with a
population of approximately /1e6 round 1 million.
</item 28>

<item 29>
Languages of India
The Eighth Schedule of the Indian Constitution lists 22 languages, which have been referred to as scheduled languages and given recognition, status and official
encouragement. In addition, the Government of India has awarded the distinction of classical language to Kannada, Malayalam, Odia, Sanskrit, Tamil and Telugu.
Classical language status is given to languages which have a rich heritage and independent nature.
</item 29>

<item 30>
Si mis campos hablaran
Si mis campos hablaran is a 1947 Chilean film directed by José Bohr and starring Chela Bon. It was entered into the 1954 Cannes Film Festival.
</item 30>

<item 31>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 31>

<item 32>
Portugal
Portuguese is the official language of Portugal. Portuguese is a Romance language that originated in what is now Galicia and Northern Portugal, originating from
Galician-Portuguese, which was the common language of the Galician and Portuguese people until the independence of Portugal. Particularly in the North of
Portugal, there are still many similarities between the Galician culture and the Portuguese culture. Galicia is a consultative observer of the Community of
Portuguese Language Countries. According to the Ethnologue of Languages, Portuguese and Spanish have a lexical similarity of 89% - educated speakers of each
language can communicate easily with one another.
</item 32>

<item 33>
Kingdom of Bohemia
After the dissolution of the Holy Roman Empire in 1806, the territory became part of the Habsburg Austrian Empire, and subsequently the Austro-Hungarian Empire
from 1867. Bohemia retained its name and formal status as a separate Kingdom of Bohemia until 1918, known as a crown land within the Austro-Hungarian Empire,
and its capital Prague was one of the empire's leading cities. The Czech language (called the Bohemian language in English usage until the 19th century) was the
main language of the Diet and the nobility until 1627 (after the Bohemian Revolt was suppressed). German was then formally made equal with Czech and eventually
prevailed as the language of the Diet until the Czech National Revival in the 19th century. German was also widely used as the language of administration in
many towns after the return of Germans immigrated and populated some areas of the country in the 13th century after the Migration Period. The royal court used
the Czech, Latin, and German languages, depending on the ruler and period.
</item 33>

<item 34>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 34>

<item 35>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 35>

<item 36>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 36>

<item 37>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 37>

<item 38>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 38>

<item 39>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 39>

<item 40>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 40>

<item 41>
Southern Europe
There are other language groupings in Southern Europe. Albanian is spoken in Albania, Kosovo, Macedoonia, and parts of Greece. Maltese is a Semitic language
that is the official language of Malta. The Basque language is spoken in the Basque Country, a region in northern Spain and southwestern France.
</item 41>

<item 42>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 42>

<item 43>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 43>

<item 44>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 44>

<item 45>
Languages of Brazil
Portuguese is the official language of Brazil, and is widely spoken by most of population. Brazilian Sign Language is also an official language, minority
languages include indigenous languages, and languages of more recent European and Asian immigrants. The population speaks or signs approximately 210 languages,
of which 180 are indigenous. Less than forty thousand people actually speak any one of the indigenous languages in the Brazilian territory.
</item 45>

<item 46>
The Official Story
The film deals with the story of an upper middle class couple who lives in Buenos Aires with an illegally adopted child. The mother comes to realize that her
daughter may be the child of a desaparecido, a victim of the forced disappearances that occurred during Argentina's last military dictatorship (1976 - 1983),
which was marred by widespread human rights violations and a genocide.
</item 46>

<item 47>
Lost in Munich
Lost in Munich () is a 2015 Czech comedy film directed by Petr Zelenka. The movie plot and title is inspired by "Lost in La Mancha", a documentary film about
Terry Gilliam's unfinished movie.
</item 47>

<item 48>
Guyana
Guyana is the only South American nation in which English is the official language. The majority of the population, however, speak Guyanese Creole, an English -
based creole language, as a first language. Guyana is part of the Anglophone Caribbean. CARICOM, of which Guyana is a member, is headquartered in Guyana's
capital and largest city, Georgetown. In 2008, the country joined the Union of South American Nations as a founding member.
</item 48>

<item 49>
Dialect
The situation in Switzerland and Liechtenstein is different from the rest of the German-speaking countries. The Swiss German dialects are the default everyday
language in virtually every situation, whereas standard German is seldom spoken. Some Swiss German speakers perceive standard German to be a foreign language.
</item 49>

<item 50>
Silent Sonata
Silent Sonata () is a 2011 Slovenian drama film directed by Janez Burger and has no dialogue. The main producers are the Slovene Stara Gara and the Irish
Fastnet Films. "Silent Sonata" is the first official Slovene-Irish-Swedish-Finnish co-production and was shot in 35 days in Slovenia and Ireland. The world
premiere took place on the International Film Festival Rotterdam in 2011. The production crew included members from at least 18 countries. The film's original
title was "Circus Fantasticus", but only in Slovenia, as it is distributed under its original title.
</item 50>
=== END ITEM id=637d6e89f4a62e12 ===
