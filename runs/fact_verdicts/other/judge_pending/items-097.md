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

=== ITEM id=f68a90e5153985b3 ===
Gold sentences and facts:
Sentence 0: Your Lie in April Cover of the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono 四 月 は 君 の 嘘 ( Shigatsu wa Kimi no Uso ) Manga Written by Naoshi Arakawa Published by Kodansha English publisher Kodansha Comics Demographic Shōnen Magazine Monthly Shōnen Magazine Original run April 6 , 2011 -- February 6 , 2015 Volumes 11 ( List of volumes ) Anime television series Directed by Kyōhei Ishiguro Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1 Pictures Licensed by Madman Entertainment Aniplex of America Anime Limited Original network Fuji TV ( Noitamina ) Original run October 9 , 2014 -- March 19 , 2015 Episodes 22 ( List of episodes ) Light novel Your Lie in April - A Six Person Etude Written by Yui Tokiumi Published by Kodansha English publisher Vertical Published November 17 , 2014 Volumes Manga Shigatsu wa Kimi no Uso : Coda Written by Naoshi Arakawa Demographic Shōnen Original run February 25 , 2015 -- October 28 , 2015 Volumes Original video animation Moments Directed by Kazuya Iwata Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1 Pictures Released May 15 , 2015 Runtime 23 minutes Live - action film Your Lie in April ( film ) Anime and Manga portal
  Fact 0.0: The cover shows the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono.
  Fact 0.1: The title is 四 月 は 君 の 嘘 (Shigatsu wa Kimi no Uso).
  Fact 0.2: The manga Shigatsu wa Kimi no Uso is written by Naoshi Arakawa.
  Fact 0.3: The manga is published by Kodansha, with English publisher Kodansha Comics.
  Fact 0.4: The manga has the Shōnen demographic and was serialized in Monthly Shōnen Magazine.
  Fact 0.5: The manga's original run was April 6, 2011 to February 6, 2015.
  Fact 0.6: The manga has 11 volumes.
  Fact 0.7: The anime television series is directed by Kyōhei Ishiguro.
  Fact 0.8: The anime television series is written by Takao Yoshioka.
  Fact 0.9: The anime television series has music by Masaru Yokoyama.
  Fact 0.10: The anime television series is by studio A-1 Pictures.
  Fact 0.11: The anime is licensed by Madman Entertainment and Aniplex of America Anime Limited.
  Fact 0.12: The anime's original network is Fuji TV (Noitamina).
  Fact 0.13: The anime's original run was October 9, 2014 to March 19, 2015.
  Fact 0.14: The anime has 22 episodes.
  Fact 0.15: The light novel Your Lie in April - A Six Person Etude is written by Yui Tokiumi.
  Fact 0.16: The light novel is published by Kodansha, with English publisher Vertical.
  Fact 0.17: The light novel was published November 17, 2014.
  Fact 0.18: The manga Shigatsu wa Kimi no Uso: Coda is written by Naoshi Arakawa.
  Fact 0.19: The manga Shigatsu wa Kimi no Uso: Coda has the Shōnen demographic.
  Fact 0.20: The manga Shigatsu wa Kimi no Uso: Coda's original run was February 25, 2015 to October 28, 2015.
  Fact 0.21: The original video animation Moments is directed by Kazuya Iwata.
  Fact 0.22: The original video animation Moments is written by Takao Yoshioka.
  Fact 0.23: The original video animation Moments has music by Masaru Yokoyama.
  Fact 0.24: The original video animation Moments is by studio A-1 Pictures.
  Fact 0.25: The original video animation Moments was released May 15, 2015.
  Fact 0.26: The original video animation Moments has a runtime of 23 minutes.
  Fact 0.27: There is a live-action film titled Your Lie in April.

Retrieved items:
<item 1>
Your Lie in April
The adaptation , slated to be released in Japan in September 2016 , will be written by Strawberry Night 's live - action scriptwriter Yukari Tatsui , and
directed by Paradise Kiss 's live - action director Takehiko Shinjō . Stage play ( edit ) In the May issue of Monthly Shōnen Magazine , it was announced that a
stage play adaptation of the manga was green - lit , and set to run on August the same year . The stage play was announced to be held at the AiiA 2.5 Theater
Tokyo from August 24 , 2017 to September 3 , 2017 , and at the Umeda Arts Theater in Osaka from September 7 , 2017 to September 10 , 2017 . The stage play is
directed by Naohiro Ise , and written by Kaori Miura . It was also revealed that the play would have live musical performances , with Yuta Matsumura performing
the piano , and Shuko Kobayashi performing the violin .
</item 1>

<item 2>
Your Lie in April
Ryōta Watari ( 渡 亮太 , Watari Ryōta ) Voiced by : Ryōta Ōsaka ( Japanese ) ; Kyle McCarley ( English ) Played by : Taishi Nakagawa ( live - action film ) ;
Masanari Wada ( stage play ) Ryōta is Kōsei 's and Tsubaki 's childhood friend , and is the captain of the school 's soccer team . He is extremely popular with
girls , and usually adopts a frivolous attitude . However , he does come up with good insights every so often . Kaori was his love interest and when they are
together , they are shown to be acting lovey - dovey , which makes Kōsei jealous . Kōsei later tells him about his feelings for Kaori , and he soon accepts this
and gives him advice .
</item 2>

<item 3>
Your Lie in April
Tsubaki Sawabe ( 澤 部 椿 , Sawabe Tsubaki ) Voiced by : Ayane Sakura ( Japanese ) ; Erica Mendez ( English ) Played by : Anna Ishii ( live - action film ) ;
Misato Kawauchi ( stage play ) Kōsei 's childhood friend and next - door neighbor , who treats him like a little brother . She is athletic and is part of the
softball club at school . Often dismayed at Kōsei 's inability to move on from his mother 's death , she attempts to get him to play the piano again in order to
make a clear decision about his future . She first denies her feelings for him but after undergoing several stages of denial , she falls in love with him ,
which she confesses to him later on .
</item 3>

<item 4>
Your Lie in April
It premiered on October 10 , 2014 in Japan and ended on March 20 , 2015 . The first opening theme song is `` Hikaru Nara '' ( 光る なら , lit . If You Will Shine )
by Goose house and the first ending theme song is `` Kirameki '' ( キラメキ , lit . Sparkle ) by wacci . The second opening song is `` Nanairo Symphony '' ( 七色
シンフォニー , Nanairo Shinfonī , lit . `` Seven Colored Symphony '' ) by Coalamode and the second ending theme is `` Orange '' ( オレンジ , Orenji ) by 7 ! ! ( Seven
Oops ) . The original soundtracks are composed by Masaru Yokoyama . In North America , Aniplex of America licensed the series within the region , who
simulcasted the series on Crunchyroll , Aniplex Channel , Hulu and Viewster . In Australia and New Zealand , the series is licensed by Madman Entertainment ,
who streamed the series on AnimeLab .
</item 4>

<item 5>
Your Lie in April
2016 ISBN 978 - 1 - 63 - 236180 - 6 `` A Promise '' ( 約束 , Yakusoku ) `` Goodbye , Hero '' ( さよなら ヒーロー , Sayonara Hīrō ) `` Caught in the Rain '' ( 雨 やどり ,
Amayadori ) `` Hand in Hand '' ( 手 と 手 , Te to Te ) 11 May 15 , 2015 ISBN 978 - 4 - 06 - 371467 - 8 ISBN 978 - 4 - 06 - 358752 - 4 ( limited edition ) December
27 , 2016 ISBN 978 - 1 - 63 - 236312 - 1 `` Snow '' ( 雪 , Yuki ) `` Again '' ( アゲイン , Agein ) `` Ballade '' ( バラード , Barādo ) `` Spring Breeze '' ( 春風 ,
Harukaze ) Anime ( edit ) See also : List of Your Lie in April episodes A-1 Pictures has aired the anime production of Your Lie in April .
</item 5>

<item 6>
Your Lie in April
The letter states that she was in love with Kōsei the whole time , and that her supposed feelings towards Watari were fabricated in order to get closer to Kōsei
without emotionally injuring Tsubaki , who also has limerent feelings towards Kōsei . Although at first consumed with grief , Kōsei finds comfort in Tsubaki ,
who promises not to abandon him . Characters ( edit ) Kōsei Arima ( 有馬 公 生 , Arima Kōsei ) Voiced by : Natsuki Hanae ( Japanese ) ; Max Mittelman ( English ) &
Piano performance by : Tomoki Sakata Played by : Kento Yamazaki ( live - action film ) ; Shintarō Anzai ( stage play ) Kōsei is a former child prodigy in
playing piano , dubbed the `` Human Metronome '' for his near - inhuman mechanical accuracy , a product of his mother 's overly strict methods of teaching . His
ability to play the piano with unparalleled precision led him to win many competitions across Japan and even be invited to play abroad .
</item 6>

<item 7>
Your Lie in April
Retrieved 24 March 2016 . External links ( edit ) Your Lie in April at Kodansha Anime official website Your Lie in April ( manga ) at Anime News Network 's
encyclopedia Kodansha Manga Award -- Shōnen 1970s Black Jack and The Three - Eyed One by Ozamu Tezuka ( 1977 ) Football Hawk by Noboru Kawasaki ( 1978 ) Tonda
Couple by Kimio Yanagisawa ( 1979 ) 1980s Susano Oh by Gō Nagai ( 1980 ) Sanshirō of 1 , 2 by Makoto Kobayashi ( 1981 ) Gakuto Retsuden by Motoka Murakami (
1982 ) The Kabocha Wine by Mitsuru Miura ( 1983 ) Bats & Terry by Yasuichi Ōshima ( 1984 ) Bari Bari Densetsu by Shuichi Shigeno ( 1985 ) Kōtarō Makaritōru !
</item 7>

<item 8>
Your Lie in April
The main cast was announced , and stars : Shintarō Anzai as Kōsei Arima , Arisa Matsunaga as Kaori Miyazono , Misato Kawauchi as Tsubaki Sawabe , Masanari Wada
as Ryōta Watari , Haruka Yamashita as Emi Igawa , and Shōjirō Yokoi as Takeshi Aiza . Additional cast was later announced , with : Takako Nakamura as Yuriko
Ochiai , Shun Mikami as Akira Takayanagi , Haruka Igarashi as Nao Kashiwagi , Kuniko Kodama as Hiroko Seto , and Ryōko Tanaka as Saki Arima . Reception ( edit )
The manga won the award for Best Shōnen Manga at the 37th Kodansha Manga Awards . It was nominated for the 5th Manga Taishō . The anime adaptation was the
winner of the Yomiuri Shimbun newspaper 's 2016 Sugoi Japan Awards . References ( edit ) Jump up ^ `` Kodansha Comics has licensed Your Lie in April ! '' .
</item 8>

<item 9>
Your Lie in April
. KODANSHA COMICS . Retrieved February 23 , 2015 . Jump up ^ `` Vertical to Release Your Lie in April Light Novel in July '' . Anime News Network . May 22 ,
2017 . Retrieved May 23 , 2017 . Jump up ^ `` Shōsetsu Shigatsu wa Kimi no Uso - 6 - nin no Etude '' 小説 四 月 は 君 の 嘘 6 人 の エチュード . Kodansha . Retrieved May 23 ,
2017 . Jump up ^ `` Shigatsu wa Kimi no Uso Manga Gets Noitamina Anime '' . Anime News Network . March 21 , 2014 . Retrieved March 21 , 2014 . ^ Jump up to : ``
Live - Action Your Lie in April Film Opens in September '' . Anime News Network . Retrieved 29 January 2016 .
</item 9>

<item 10>
Your Lie in April
Nē , Mama Kī Te Yo ) 5 January 17 , 2013 ISBN 978 - 4 - 06 - 371359 - 6 December 29 , 2015 ISBN 978 - 1 - 63 - 236175 - 2 `` Falling '' ( 墜ちる , Ochiru ) `` The
Scenery When I 'm with You '' ( 君 と いた 景色 , Kimi Toita Keshiki ) `` Along the Railroad Track '' ( 線路 沿い の 道 , Senro - zoi no Michi ) `` Under the Bridge '' ( 橋
の 下 , Hashi no Shita ) 6 May 17 , 2013 ISBN 978 - 4 - 06 - 371375 - 6 March 29 , 2016 ISBN 978 - 1 - 63 - 236176 - 9 `` Candied Apple '' ( りんご 飴 , Ringo Ame )
`` Twinkle , Twinkle , Little Star '' ( トゥインク ル リトル スタ ,
</item 10>

<item 11>
Your Lie in April
Little Star '' ( トゥインク ル リトル スタ , Tuinkuru Ritoru Sta ) `` Spurred to Action '' ( つき 動かす , Tsuki Ugokasu ) `` Rays of Light '' ( 射す 光 , Sasu Hikari ) 7
September 17 , 2013 ISBN 978 - 4 - 06 - 371387 - 9 April 26 , 2016 ISBN 978 - 1 - 63 - 236177 - 6 `` Connection '' ( つながる , Tsunagaru ) `` A Chain '' ( 連鎖 ,
Rensa ) `` Superimposed Outlines '' ( 車 なる 輪郭 , Kurumanaru Rinkaku ) `` Footprints '' ( 足跡 , Ashiato ) 8 January 17 , 2014 ISBN 978 - 4 - 06 - 371405 - 0 July 5
, 2016 ISBN 978 - 1 - 63 - 236178 - 3 `` Liar '' ( うそつき ,
</item 11>

<item 12>
Your Lie in April
Your Lie in April - Wikipedia Your Lie in April Jump to : navigation , search This article is about the manga and anime . For the live - action film adaptation
, see Your Lie in April ( film ) . Your Lie in April Cover of the first tankōbon volume featuring Kōsei Arima and Kaori Miyazono 四 月 は 君 の 嘘 ( Shigatsu wa Kimi
no Uso ) Manga Written by Naoshi Arakawa Published by Kodansha English publisher Kodansha Comics Demographic Shōnen Magazine Monthly Shōnen Magazine Original
run April 6 , 2011 -- February 6 , 2015 Volumes 11 ( List of volumes ) Anime television series Directed by Kyōhei Ishiguro Written by Takao Yoshioka Music by
Masaru Yokoyama Studio A-1 Pictures Licensed by Madman Entertainment Aniplex of America Anime Limited Original network Fuji TV ( Noitamina ) Original run
October 9 , 2014 -- March 19 ,
</item 12>

<item 13>
Your Lie in April
An anime television series adaptation by A-1 Pictures aired from October 2014 to March 2015 on Fuji TV 's Noitamina block . A live - action film adaptation of
the same name was released in September 2016 . Contents ( hide ) 1 Plot 2 Characters 3 Media 3.1 Manga 3.1. 1 Volume list 3.2 Anime 3.3 Live - action film 3.4
Stage play 4 Reception 5 References 6 External links Plot ( edit ) Piano prodigy Kōsei Arima dominated various music competitions and has become famous among
child musicians , but also controversial . After the death of his abusive mother , who was also his coldhearted instructor who forced him to play the piano
emotionlessly , he had a mental breakdown at the age of eleven while performing at a piano recital which resulted in him no longer being able to hear the sound
of his piano even though his hearing was perfectly fine .
</item 13>

<item 14>
Your Lie in April
He confessed to Tsubaki and dated her , but suggested they break up after realizing Tsubaki 's actual feelings for Kōsei , covering it up through saying that he
found someone else he loves . Nao Kashiwagi ( 柏木 奈緒 , Kashiwagi Nao ) Voiced by : Shizuka Ishigami ( Japanese ) ; Julie Ann Taylor ( English ) Played by :
Haruka Igarashi ( stage play ) Kashiwagi is a good friend of Tsubaki 's who often gives her advice . Kashiwagi succeeded in breaking Tsubaki 's stubbornness to
realize and admit her feelings for Kōsei . Near the end it is established that most of the advice she gives Tsubaki comes from her being a fan of BL ( Boys '
love ) manga , not from personal dating experience . Takahiko Arima ( 有馬 隆彦 , Arima Takahiko ) Voiced by : Kenji Hamada Takahiko is Kousei 's father .
</item 14>

<item 15>
Your Lie in April
wikipedia.org/w/index.php?title=Your_Lie_in_April&oldid=838327454 '' Categories : Manga series 2011 manga 2014 anime television series 2015 manga 2015 anime
OVAs 2015 comics endings 2015 Japanese television series endings A-1 Pictures Comedy - drama anime and manga Kodansha manga Madman Entertainment anime Manga
adapted into films Music - themed anime and manga NoitaminA Romance anime and manga School anime and manga Shōnen manga Slice of life anime and manga Tragedy
anime and manga Works about pianos and pianists Winner of Kodansha Manga Award ( Shōnen ) Hidden categories : CS1 Japanese - language sources ( ja ) Articles
containing Japanese - language text Official website different in Wikidata and Wikipedia Talk Contents About Wikipedia Azərbaycanca Català Español Français 한국어
Bahasa Indonesia Italiano Nederlands 日本 語 Norsk Português Română Русский Simple English Suomi Tagalog ไทย Tiếng Việt 中文 11 more Edit links This page was last
edited on 26 April 2018 , at 09 : 28 .
</item 15>

<item 16>
Your Lie in April
2014 -- March 19 , 2015 Episodes 22 ( List of episodes ) Light novel Your Lie in April - A Six Person Etude Written by Yui Tokiumi Published by Kodansha English
publisher Vertical Published November 17 , 2014 Volumes Manga Shigatsu wa Kimi no Uso : Coda Written by Naoshi Arakawa Demographic Shōnen Original run February
25 , 2015 -- October 28 , 2015 Volumes Original video animation Moments Directed by Kazuya Iwata Written by Takao Yoshioka Music by Masaru Yokoyama Studio A-1
Pictures Released May 15 , 2015 Runtime 23 minutes Live - action film Your Lie in April ( film ) Anime and Manga portal Your Lie in April , known in Japan as
Shigatsu wa Kimi no Uso ( 四 月 は 君 の 嘘 ) or just simply Kimiuso , is a Japanese manga series written and illustrated by Naoshi Arakawa . The series was
serialized in Kodansha 's Monthly Shōnen Magazine from April 2011 to May 2015 .
</item 16>

<item 17>
Your Lie in April
Kōsei has n't touched in four years ( he was fifteen in the series ) the piano , and views the world in monochrome , without any flair or color , resigning
himself to living out his life with his childhood friends , Tsubaki and Watari , until , one day , a girl changes everything . Kaori Miyazono , an audacious ,
free - spirited , fourteen - year - old violinist whose playing style reflects her manic personality , helps Kōsei return to the music world and shows that it
should be free and mold - breaking unlike the structured and rigid style Kōsei was used to , and as she continues to uplift him , he quickly realizes that he
loves her , though she already likes Watari . However , while performing together ( Kōsei having been dragged into it by Kaori ) , Kaori suddenly collapses
after a moving performance and is hospitalised . At first Kaori says that she is anaemic and just needs some routine testing , but this is revealed to be a lie
when flashes of her past reveal her collapsing and bleeding many times before .
</item 17>

<item 18>
Your Lie in April
Kaori Miyazono ( 宮園 かをり , Miyazono Kawori ) Voiced by : Risa Taneda ( Japanese ) ; Erica Lindbeck ( English ) & Violin performance by : Yūna Shinohara Played by
: Suzu Hirose ( live - action film ) ; Arisa Matsunaga ( stage play ) Kaori is Tsubaki 's classmate ; she is a free - spirited violinist who has drawn much
criticism from judging panels due to her unwillingness to adhere strictly to the score , but is highly favored by audiences that hear her playing . Kaori first
met Kōsei when she asked Tsubaki to set her up with Watari . As their friendship grew , she eventually convinced Kōsei to play the piano again , first as her
accompanist and later in a piano competition . It is revealed at the end of the anime , in a letter addressed to Kōsei , that she had asked to be set up with
Watari in order to meet Kōsei , knowing that Watari and Tsubaki were good friends of his .
</item 18>

<item 19>
Your Lie in April
Kodansha . Retrieved January 27 , 2016 . Jump up ^ `` Your Lie in April 9 '' . Penguin Random House . Retrieved April 11 , 2016 . Jump up ^ 四 月 は 君 の 嘘 ( 10 ) (
Your Lie in April ( 10 ) ) ( in Japanese ) . Kodansha . Retrieved January 27 , 2016 . Jump up ^ `` Your Lie in April 10 '' . Penguin Random House . Retrieved
November 6 , 2016 . Jump up ^ `` Your Lie in April 11 '' . Penguin Random House . Retrieved April 11 , 2016 . Jump up ^ `` Goose House to Perform Opening ,
Cover Songs for Shigatsu wa Kimi no Uso Anime '' . Anime News Network . August 15 , 2014 . Retrieved August 3 , 2017 . Jump up ^ `` Coala Mode , 7 ! ! Perform
Theme Songs For Your Lie in April Anime 's 2nd Half '' . Anime News Network .
</item 19>

<item 20>
Your Lie in April
The series is licensed in the United Kingdom and Ireland by Anime Limited . The series was later made available on Netflix with the English dub , as well as
English subtitles . Live - action film ( edit ) Main article : Your Lie in April ( film ) On August 24 , 2015 , the domain ' kimiuso-movie.jp ' was registered
under Toho , a Japanese film production and distribution company , which made fans believe that a movie adaptation was in the works . Speculations were
confirmed in September 2015 when the main cast was announced for the live - action adaptation of the series : Kento Yamazaki as Kōsei Arima , Suzu Hirose as
Kaori Miyazono , E-girls ' Anna Ishii as Tsubaki Sawabe , and Taishi Nakagawa as Ryōta Watari . While the original story depicts the characters in their junior
high year , it is announced that they will be in their second - year of high school in the film .
</item 20>
=== END ITEM id=f68a90e5153985b3 ===

=== ITEM id=ecd7f525213ecac3 ===
Gold sentences and facts:
Sentence 0:  The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI Studios in London, which was soon renamed Abbey Road Studios.
  Fact 0.0: The title and cover are an homage to the Beatles album Abbey Road.
  Fact 0.1: 926 East McLemore Avenue is the address of the Stax Studios in Memphis.
  Fact 0.2: Abbey Road was the address of EMI Studios in London.
  Fact 0.3: EMI Studios in London was soon renamed Abbey Road Studios.
Sentence 1:  This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
  Fact 1.0: This road is best known for the Abbey Road Studios.
  Fact 1.1: This road is best known for the 1969 album Abbey Road by The Beatles.

Retrieved items:
<item 1>
City of Westminster Magistrates' Court
The City of Westminster Magistrates' Court was a magistrates' court located at 70 Horseferry Road, in the City of Westminster, London.

 It was originally called Horseferry Road Magistrates' Court, after the road in which it was sited.

 However, it was renamed in July 2006 following the closure of Bow Street Magistrates' Court.

 It served as the court where the Chief Magistrate of England and Wales sat, and all extradition and terrorism-related cases passed through the court.

 The court closed permanently on 22 September 2011, and was replaced on 27 September 2011 with Westminster Magistrates' Court, built on the site of Marylebone
Magistrates' Court at 181 Marylebone Road.
</item 1>

<item 2>
Temple Bar, London
Temple Bar was the principal ceremonial entrance to the City of London on its western side from the City of Westminster.

 It is situated on the historic royal ceremonial route from the Tower of London to the Palace of Westminster, the two chief residences of the mediaeval English
monarchs, and from the Palace of Westminster to St Paul's Cathedral.

 The road east of Temple Bar and within the City is Fleet Street, the road to the west, in Westminster, is The Strand.

 At Temple Bar the Corporation of the City of London formerly erected a barrier to regulate trade into the City.

 The 19th century Royal Courts of Justice are located next to it on its north side, having been moved from Westminster Hall.

 To its south is the Temple Church and the Inner Temple and Middle Temple Inns of Court.

 As the most important entrance to the City of London from Westminster, it was formerly long the custom for the monarch to halt at Temple Bar before entering
the City of London, in order for the Lord Mayor to offer the Corporation's pearl-encrusted Sword of State as a token of loyalty.
</item 2>

<item 3>
Doughty Street
Doughty Street is a broad tree lined street in the Holborn district of the London Borough of Camden.

 The southern part is a continuation of the short John Street, which comes off Theobald's Road.

 The northern part crosses Guilford Street and ends at Mecklenburgh Square.

 The street is named after a landlord of the area at the time it was built, Henry Doughty.
</item 3>

<item 4>
Sunset Strip
Sunset Strip is the mile-and-a-half (2.4 km) stretch of Sunset Boulevard that passes through West Hollywood, California.

 It extends from West Hollywood's eastern border with Hollywood at Crescent Heights Boulevard to its western border with Beverly Hills at Sierra Drive.

 Sunset Strip is probably the best-known portion of Sunset Boulevard, with boutiques, restaurants, rock clubs, and nightclubs.

 It is also known for its array of huge, colorful billboards.
</item 4>

<item 5>
Stax Museum of American Soul Music
The Stax Museum of American Soul Music is a museum located in Memphis, Tennessee, at 926 East McLemore Avenue, the former location of Stax Records.

 It is operated by Soulsville USA, which also operates the adjacent Stax Music Academy.
</item 5>

<item 6>
Lucerna Music Bar
Lucerna Music Bar is a concert club housed within the Lucerna Palace, located on a hallway or "passage" that connects Vodičkova and Štěpánská streets near
historic Wenceslas Square, in the New Town (Nové mesto) area of Prague in the Czech Republic.

 The name Lucerna means "lantern" in Czech.

 Lucerna Palace is an Art Nouveau building built by former President Václav Havel's family.

 The Lucerna Music Bar is one of the venues within Lucerna Palace involved in the Prague International Jazz Festival and the AghaRTA Prague Jazz Festival.

 It was used for the Václav Havel Tribute Concert, held in Václav Havel's honor, upon his death in 2011.

 The Lucerna Music Bar is similar in size to Washington, DC's , Cleveland's Agora Theatre and Ballroom, Philadelphia's Trocadero Theatre, or Baltimore's Rams
Head Live!

, however the selection of artists is more international.

 The Lucera Music Bar has played a role in giving exposure to many bands from the Czech Republic and around the world.
</item 6>

<item 7>
Abbey Road, London
Abbey Road is a thoroughfare in the borough of Camden and the City of Westminster in London, running roughly northwest to southeast through St. John's Wood,
near Lord's Cricket Ground.

 It is part of the B507 road.

 This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
</item 7>

<item 8>
Temple Bar, London
The term "Temple Bar" strictly refers to a notional bar or barrier across the route, but is commonly used to refer to the 17th-century ornamental Baroque arched
gateway designed by Christopher Wren which spanned the road until its removal in 1878.

 Wren's arch was preserved and was re-erected in 2004 in the City, in Paternoster Square next to St Paul's Cathedral.
</item 8>

<item 9>
Westminster tube station
Westminster is a London Underground station in the City of Westminster.

 It is served by the Circle, District and Jubilee lines.

 On the Circle and District lines, the station is between St. James's Park and Embankment, and on the Jubilee line it is between Green Park and Waterloo.

 It is in Travelcard Zone 1.

 The station is located at the corner of Bridge Street and Victoria Embankment and is close to the Houses of Parliament, Westminster Abbey, Parliament Square,
Whitehall, Westminster Bridge, and the London Eye.

 Also close by are Downing Street, the Cenotaph, Westminster Millennium Pier, the Treasury, the Foreign and Commonwealth Office, and the Supreme Court.
</item 9>

<item 10>
Westminster
Westminster ( ) is an area of central London within the City of Westminster, part of the West End, on the north bank of the River Thames.

 Westminster's concentration of visitor attractions and historic landmarks, one of the highest in London, includes the Palace of Westminster, Buckingham Palace,
Westminster Abbey and Westminster Cathedral.
</item 10>

<item 11>
McLemore Avenue
McLemore Avenue is a 1970 album by Booker T. & the M.G.s, consisting entirely of mostly instrumental covers of songs from the Beatles' album "Abbey Road"
(released only months earlier, in September 1969).

 The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI
Studios in London, which was soon renamed Abbey Road Studios.
</item 11>

<item 12>
Bogle-L'Ouverture Publications
Bogle-L’Ouverture Publications (BLP) is a radical London-based publishing company founded in 1968 by Guyanese activists Jessica Huntley (23 February 1927 – 13
October 2013) and Eric Huntley (born 25 September 1929).

 Named in honour of two outstanding liberation fighters in Caribbean history, Toussaint L'Ouverture and Paul Bogle, the company began operating during a period
in the UK when "books by Black authors or written with a sympathetic view of Black people’s history and culture were rare in mainstream bookshops in the UK."

 Alongside New Beacon Books (founded in 1966) and Allison & Busby (founded in 1967), BLP was one of the first black-owned independent publishing companies in
the UK.

 BLP has been described as "a small, unorthodox, self-financing venture that brought a radical perspective to non-fiction, fiction, poetry and children's
books."
</item 12>

<item 13>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 13>

<item 14>
Come Together
"Come Together" is a song by the Beatles written primarily by John Lennon and credited to Lennon–McCartney.

 The song is the opening track on the album "Abbey Road" and was also released as a single coupled with "Something".

 The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
</item 14>

<item 15>
Greenwich Avenue
Greenwich Avenue, formerly Greenwich Lane, is a southeast-northwest avenue located in the Greenwich Village neighborhood of Manhattan, New York City.

 It extends from the intersection of 6th Avenue and 8th Street at its southeast end to its northwestern end at 8th Avenue between 14th Street and 13th Street.

 It is sometimes confused with Greenwich Street.

 Construction of West Village Park, bounded by Greenwich Avenue, 7th Avenue, and 12th Street, began in 2016.
</item 15>

<item 16>
Nashville Terminal Subdivision
There are two crossings near each other, Williams Ave and Nesbitt Lane at Amqui.

 From here the Terminal goes south about 2 miles to the Nashville National Cemetery to the first major location, known as Ekin, 000179, where there is a cross
over track from number 1 to number 2 track (left to right track).

 There is also the first EDD (Defect Detector) at 000179.1.

 Few more miles southward, the next major location appears.

 At 000181.0, Maplewood is a major location for the Terminal.

 From here the regular Terminal goes south to swap crews at Kayne Ave, and the right side, Radnor Cutoff, detours the city and gives yard departures and
arrivals direct access to and from Radnor yard to cities like Louisville and Chicago.

 The Cutoff runs from Maplewood to Shelby Park double track.

 From Shebly the track converges into one to pass the historic Shelby bridge, then it opens back to double track.

 From there, the cutoff hits the Intermediates at 0BA187.0 known as Chicken Pike.
</item 16>

<item 17>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 17>

<item 18>
Nashville Terminal Subdivision
From here, the main continues south until the CR Cumberland River Swingbridge, where the main converges into a single track shortly to cross the bridge.

 At this point, trains had been running at track speed of around 40.

 From the drawbridge into town, speed is reduced to around 10.

 After the bridge is passed, the main returns to double track in downtown.

 On the #1 track about a half a mile south, another connecting track is present.

 This is the Wye track that connects the main with the Bruceton side, while rarely used for mainline trains, locals and river jobs use it.

 The location is known as 8th Avenue or 8th Avenue Wye.

 The main then runs down to Kayne Ave, the central hotbed of all Nashville thru traffic.

 The Memphis, Tennessee Ex-L&N Bruceton Subdivision meets with the Terminal.

 The Bruceton Sub begins at Church Street at 00N0.0.

 The line then runs single track until 00N0.7 "11th Avenue" where it turns into double track and also meets the aforementioned, Wye track.
</item 18>

<item 19>
List of roads named after Mahatma Gandhi
Mahatma Gandhi Road which is also used in its abbreviated form as M. G. Road, named after Mahatma Gandhi.

 M. G. Road is one of the most frequently used road names in India, Agra having two of them.

 Several other Indian cities have a road by this name.

 In 2010, attempts were made to rename Hillcroft Avenue in Houston, Texas to Mahatma Gandhi Avenue but the proponents were unable to secure signatures from 75%
of the property owners.

 As a result, the group settled for renaming the areas around Hillcroft Avenue to Mahatma Gandhi district.

 In Kolkata, Central Road was renamed Harrison Road in 1892 after Sir Henry Leland Harrison, then the chairman of Calcutta Corporation.

 It has recently been renamed yet again to Mahatma Gandhi Road.

 In many cities in South India, Mahatma Gandhi Road is popularly known by other names.

 In Chennai, it is known as Nungambakkam High Road.

 In Coimbatore, Mahatma Gandhi Road is popularly known by Avarampalayam Road.
</item 19>

<item 20>
2120 South Michigan Ave.
2120 South Michigan Ave. is the fifteenth studio album by George Thorogood and the Destroyers.

 It was released on June 14, 2011 on the Capitol Records label.

 The album peaked at #2 on the "Billboard" Top Blues Albums chart.

 The title refers to the address of the offices and recording studios of Chess Records in Chicago.

 The album contains ten covers of songs recorded on Chess Records by artists such as Chuck Berry, Bo Diddley, Willie Dixon, and Muddy Waters; plus a cover of
The Rolling Stones' instrumental "2120 South Michigan Avenue" and two original songs about Chess Records artists.

 Capitol Records approached Thorogood with the idea for the album and selected most of the songs.

 Buddy Guy and Charlie Musselwhite perform on the album, although their work was added after primary recording was complete.
</item 20>
=== END ITEM id=ecd7f525213ecac3 ===

=== ITEM id=f72d2f880f5754d7 ===
Gold sentences and facts:
Sentence 0: Disteghil Sar or Distaghil Sar (Urdu: ‎ ) is the highest mountain in the Hispar Muztagh, a subrange of the Karakoram mountain range, in Gilgit-Baltistan.
  Fact 0.0: Disteghil Sar is also called Distaghil Sar.
  Fact 0.1: Disteghil Sar is the highest mountain in the Hispar Muztagh.
  Fact 0.2: The Hispar Muztagh is a subrange of the Karakoram mountain range.
  Fact 0.3: Disteghil Sar is in Gilgit-Baltistan.
Sentence 1:  The mountain has an about 3 km long top ridge above 7400m with three distinct summits: (north)west 7885m, central 7760 m, and (south)east 7696m or 7535m ().
  Fact 1.0: Disteghil Sar has a top ridge about 3 km long.
  Fact 1.1: The top ridge of Disteghil Sar is above 7400 m.
  Fact 1.2: Disteghil Sar has three distinct summits.
  Fact 1.3: The (north)west summit of Disteghil Sar is 7885 m high.
  Fact 1.4: The central summit of Disteghil Sar is 7760 m high.
  Fact 1.5: The (south)east summit of Disteghil Sar is 7696 m or 7535 m high.
Sentence 2:  Its summit has an elevation of 7295 m and it is the highest peak in the Yengisogat subrange of the Karakoram.
  Fact 2.0: The summit of Disteghil Sar has an elevation of 7295 m.
  Fact 2.1: Disteghil Sar is the highest peak in the Yengisogat subrange of the Karakoram.

Retrieved items:
<item 1>
List of Austrian mountain climbers
This is a list of Austrian mountaineers.

 On 5 of the 14 Eight-thousanders Austrians have made the first ascent, more than any other nation can claim.

 Out of the total of 9 Austrian mountaineers who made first ascents of Eight-thousanders, 3 have been members of the Edelweiss Club Salzburg, an association of
mountaineers founded in Salzburg in 1881
</item 1>

<item 2>
Sher-bakar
Sher-bakar is a two-player abstract strategy board game from Punjab, India.

 It is a hunt game.

 It uses an Alquerque board, and therefore, Sher-bakar is specifically a tiger hunt game (or tiger game).

 There are two tigers attempting to elude and capture as many of the other player's pieces which in other hunt games in this part of the world is often referred
to as a goat, cows, lamb, or men.

 An interesting and uncommon feature in this game is that the goats, cows, lamb, or men are piled up on four points of the board at the beginning of the game.

 Piling up pieces is an unusual feature in hunt games or any board game in general.

 The only other hunt game that uses this feature is Bagh bandi, a game closely related to Sher-bakar.

 Hereinforth, the white pieces will be referred to as goats.
</item 2>

<item 3>
Dylewska Góra
Dylewska Góra (German: "Kernsdorfer Höhe" ) is a hill located in northeastern Poland, south of the town of Ostróda, in the Warmian-Masurian Voivodeship.

 With elevation of 312 metres above sea level, it is one of the highest points of northern and central Poland.

 Dylewska Góra is a morainic hill, with its eastern and northern slopes covered by beech forest.

 On top there is a TV tower, as well as a 37-metre-high observation tower, which provides views of area up to 50 kilometres away.
</item 3>

<item 4>
Distinguished Service Cross (United States)
The Distinguished Service Cross is the second highest military award that can be given to a member of the United States Army (and previously, the United States
Army Air Forces and the United States Air Force), for extreme gallantry and risk of life in actual combat with an armed enemy force.

 Actions that merit the Distinguished Service Cross must be of such a high degree that they are above those required for all other U.S. combat decorations but
do not meet the criteria for the Medal of Honor.

 The Distinguished Service Cross is equivalent to the Navy Cross (Navy and Marine Corps), the Air Force Cross (Air Force), and the Coast Guard Cross (Coast
Guard).
</item 4>

<item 5>
Glenwood Caverns Adventure Park
Glenwood Caverns Adventure Park is an adventure park located above Glenwood Springs, Colorado, about 160 miles west of Denver.

 Prior to 2003, only cave tours were available until a major expansion took place.

 The park is unique because it sits at an altitude of 7,100 feet on a mountain above Glenwood.

 Today, the park features numerous attractions in addition to the cave tours.
</item 5>

<item 6>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 6>

<item 7>
Passu Sar
Passu Sar (Urdu: ‎ ; or Passu Sar, Passu I) is a mountain peak in the Batura Muztagh, a sub-range of the Karakoram mountain range, located in the Gilgit
District of Gilgit-Baltistan, Pakistan, west of the Hunza Valley.

 It is the high point of the Passu massif, which also includes Passu Diar (or "Passu East", "Pasu II").

 The peak lies on the main ridge of the Batura Muztagh, about 7 km (4 mi) east of Batura Sar.
</item 7>

<item 8>
Yutmaru Sar
Yutmaru Sar is a mountain in the Hispar mountain range, a subrange of the Karakoram.

 At an elevation of 7283 m it is the 88th highest mountain in the world.

 Yutmaru Sar is located in Gilgit-Baltistan, Pakistan.

 It was first climbed in 1980.
</item 8>

<item 9>
The Crown (mountain)
The Crown, also known as Huang Guan Shan and sometimes Crown Peak, is a mountain in the Karakoram mountain range in China.

 It is located in the Xinjiang Uyghur Autonomous Region of China.

 Its summit has an elevation of 7295 m and it is the highest peak in the Yengisogat subrange of the Karakoram.
</item 9>

<item 10>
Elhovo Gap
Elhovo Gap (Elhovska Sedlovina \'el-hov-ska se-dlo-vi-'na\) is a 420 m high saddle extending 1 km in west-southwest–east-northeast direction from Gleaner
Heights to Leslie Hill, Livingston Island in the South Shetland Islands, Antarctica which forms part of the overland route between Bowles Ridge and Vidin
Heights.

 The saddle is named after the Bulgarian town of Elhovo, in association with the artificial Christmas tree ('elha' in Bulgarian) brought by the Tangra 2004/05
Survey team (Lyubomir Ivanov and Doychin Vasilev) to their bivouac at Leslie Hill occupied 24–28 December 2004, making in the process the first crossing of
Elhovo Gap.
</item 10>

<item 11>
Dehradun
Dehradun ( ) or Dehra Dun is the capital city of Uttarakhand, a state in the northern part of India.

 Located in the Garhwal region, it lies 236 km north of India's capital New Delhi and is one of the "Counter Magnets" of the National Capital Region (NCR) being
developed as an alternative centre of growth to help ease the migration and population explosion in the Delhi metropolitan area and creation highways to
establish a smart city at Dehradun.
</item 11>

<item 12>
Hispar Muztagh
Hispar Muztagh is a sub-range of the Karakoram mountain range.

 It is located in the Gojal region of Gilgit-Baltistan, Pakistan, north of Hispar Glacier, south of Shimshal Valley, and east of the Hunza Valley.

 It is the second highest sub-range of the Karakoram, the highest being the Baltoro Muztagh.

 The highest mountain in the range is Distaghil Sar (7,885m/25,869 ft).
</item 12>

<item 13>
Kezhen Peak
Kezhen Peak, also known as Karpogo Sar, is a mountain in the Karakoram mountain range.

 It is located in the Xinjiang Autonomous Region of China.
</item 13>

<item 14>
Momhil Sar
Momhil Sar, or Mumhail Sar as pronounced in Wakhi is at 7343 m above sea level, is the 64th highest mountain peak in the world.

 Mumhail Sar in Wakhi means the mountain that overlooks or is above Grandmother's cattle pen or paddock.

 It is situated in the Hispar Muztagh subrange of the Karakoram range, a few kilometres to the north-west of its parent peak Trivor.
</item 14>

<item 15>
Kanjut Sar
Kanjut Sar (Urdu: کنجت سر‎ ) or Kunjudh Sar as pronounced in "Wakhi" is a mountain located in the Hispar Muztagh, a subrange of the Karakoram mountain range.

 Kunjudh Sar in wakhi language mean that which overlooks Kunjudh, or above Kunjudh, while Khujudh is the wakhi name for Lower Hunza.

 It is the 26th highest mountain on Earth and the 11th highest in Pakistan.
</item 15>

<item 16>
Distaghil Sar
Disteghil Sar or Distaghil Sar (Urdu: ‎ ) is the highest mountain in the Hispar Muztagh, a subrange of the Karakoram mountain range, in Gilgit-Baltistan.

 It is the 19th highest mountain on earth and the 7th highest peak in Pakistan.

 Destghil sar is a Wakhi language word, that means "above the inner ranch."

 The mountain has an about 3 km long top ridge above 7400m with three distinct summits: (north)west 7885m, central 7760 m, and (south)east 7696m or 7535m ().
</item 16>

<item 17>
Crystal Mountain (British Columbia)
Crystal Mountain Resort was a small day-use ski area near West Kelowna, British Columbia, Canada.

 It has two chairlifts and one surface lift: a GMD Mueller doublechair, a Leitner-Poma triplechair, and a Doppelmayr T-bar.

 The ski area has 30 designated groomed runs and the resort also has many different tree trails and some glades.

 Despite the smaller size of the resort, which is considerably smaller than neighbouring resorts such as Big White Ski Resort and Silver Star Mountain Resort,
the mountain is of good size and is a popular destination for both experienced and first-time skiers, snowboarders and snowshoers.

 Despite the lower elevation, the resort receives heavy snowfall each year with many powder days throughout the winter season.

 It was long known as Last Mountain Ski Resort but has since changed its name to Crystal Mountain Resort in 1992.

 Crystal Mountain Resort offers lessons for skiing and snowboarding as well as offering rentals for snowshoeing.

 It has not been in operation since 2014 due to a lift malfunction of the Blue doublechair.
</item 17>

<item 18>
Mingli Sar
Mingli Sar is a mountain located in the Shimshal valley in Gilgit-Baltistan, Pakistan.

 The mountain, located in the Karakoram mountain range, is 6050 meters high and located at the southernmost part of the Pamir mountain range.

 It was first climbed in 1988 by the famous Pakistani climber Nazir Sabir.

 Shimshal lake sits at the base of the mountain.

 China is located to the north, while to the left is the Hindukush mountain range.

 K2 is located on the south eastern side of the valley.
</item 18>

<item 19>
Ghorahi
Ghorahi (Nepali: घोराही उपमहानगरपालिका) is the largest sub-metropolitan and seventh largest city of Nepal.

 The city (formerly Tribhuvannagar) lies in Province no 5 in Mid-Western part of Nepal .

It is the largest city of Dang Deukhuri District of southwest Nepal.

 Located in the Inner Terai region, it lies 413 kilometres (257 mi) south-west of Nepal's capital Kathmandu and is one of the "Counter Magnets" being developed
as an alternative centre of growth to help ease the migration and population explosion in the Kathmandu metropolitan area.It is the largest city of Rapti Region
and is surrounded by the Sivalik in the south and Mahabharat range of Hills in the north.
</item 19>

<item 20>
Yengisogat
The Yengisogat range (音苏盖提 ), also known as the Wesm Mountains, is a Chinese subrange of the Karakoram mountain range.

 It lies north of the Baltoro Muztagh, home of the eight-thousanders of the Karakoram.

 The highest peak is Huangguan Shan, or Crown Peak, 7,265 m (23,835 ft) (also sometimes given as 7,295 m/23,934 ft).
</item 20>
=== END ITEM id=f72d2f880f5754d7 ===

=== ITEM id=806a9a17174cffe9 ===
Gold sentences and facts:
Sentence 0: Doris May Lessing, CH ("née" Tayler; 22 October 1919  – 17 November 2013) was a British novelist, poet, playwright, librettist, biographer and short story writer.
  Fact 0.0: Doris May Lessing, CH, was born Doris May Tayler (née Tayler).
  Fact 0.1: Doris May Lessing was born on 22 October 1919.
  Fact 0.2: Doris May Lessing died on 17 November 2013.
  Fact 0.3: Doris May Lessing was a British novelist.
  Fact 0.4: Doris May Lessing was a British poet.
  Fact 0.5: Doris May Lessing was a British playwright.
  Fact 0.6: Doris May Lessing was a British librettist.
  Fact 0.7: Doris May Lessing was a British biographer.
  Fact 0.8: Doris May Lessing was a British short story writer.
Sentence 1: Philip Kindred Dick (December 16, 1928 – March 2, 1982) was an American writer notable for publishing works of science fiction.
  Fact 1.0: Philip Kindred Dick was born on December 16, 1928.
  Fact 1.1: Philip Kindred Dick died on March 2, 1982.
  Fact 1.2: Philip Kindred Dick was an American writer.
  Fact 1.3: Philip Kindred Dick is notable for publishing works of science fiction.

Retrieved items:
<item 1>
Roger Lancelyn Green
Roger (Gilbert) Lancelyn Green (2 November 1918 – 8 October 1987) was a British biographer and children's writer.

 He was an Oxford academic who formed part of the Inklings literary discussion group along with C. S. Lewis and J. R. R. Tolkien.
</item 1>

<item 2>
The Philip K. Dick Reader
The Philip K. Dick Reader is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Citadel Twilight in 1997.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Imaginative Tales", "Fantastic Universe" and "Space Science
Fiction".

 It is identical in content and order to the edition of volume 3 of the Collected Stories of Philip K. Dick produced by the same publisher apart from the
substitution of three stories in positions 21-23 of 24 and the omission of the end notes in the Collected Stories edition.

 At press time, stories 21 and 24 had already been made into successful movie adaptations and stories 22 and 23 had been optioned.
</item 2>

<item 3>
The entries profile writers, scholars, artists, publishers, and advocates. Highlights include computer scientist Nuria Oliver’s data-science leadership and
human-behavior research; Helen Keller’s childhood story “The Frost King”; Booker Prize winner Keri Hulme; Alice Walker’s Pulitzer-winning *The Color Purple* and
anti-FGM work; and Lucille Watahomigie’s Hualapai language revitalization. Others include novelists Sarra Manning and Kim Edwards, poet Tara Betts
</item 3>

<item 4>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 4>

<item 5>
Adjustment Team
"Adjustment Team" is a science fiction short story by American writer Philip K. Dick.

 It was first published in "Orbit Science Fiction" (September–October 1954, No. 4) with illustration by Faragasso.

 It was later reprinted in "The Sands of Mars and Other Stories" (Australian) in 1958, "The Book of Philip K. Dick" in 1973, "The Turning Wheel and Other
Stories" (United Kingdom) in 1977, "The Collected Stories of Philip K. Dick" in 1987 (Underwood–Miller), 1988 (Gollancz, United Kingdom), 1990 (Citadel
Twilight, United States), "Selected Stories of Philip K. Dick" in 2002 and in "The Early Work of Philip K. Dick, Volume One: The Variable Man & Other Stories"
in 2009.
</item 5>

<item 6>
Douglas Hill
Douglas Arthur Hill (6 April 1935 – 21 June 2007) was a Canadian science fiction author, editor and reviewer.

 He was born in Brandon, Manitoba, the son of a railroad engineer, and was raised in Prince Albert, Saskatchewan.

 An avid science fiction reader from an early age, he studied English at the University of Saskatchewan (where he earned an Honours B.A. in 1957) and at the
University of Toronto.

 He married fellow writer and U. of S. alumna Gail Robinson (writer) in 1958; they moved to Britain in 1959, where he worked as a freelance writer and editor
for Aldus Books.

 In 1967–1968 he served as Assistant Editor of the controversial "New Worlds" science fiction magazine under Michael Moorcock.
</item 6>

<item 7>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 7>

<item 8>
Doris Lessing
Doris May Lessing, CH ("née" Tayler; 22 October 1919  – 17 November 2013) was a British novelist, poet, playwright, librettist, biographer and short story
writer.

 Her novels include "The Grass Is Singing" (1950), the sequence of five novels collectively called "Children of Violence" (1952–69), "The Golden Notebook"
(1962), "The Good Terrorist" (1985), and five novels collectively known as "Canopus in Argos: Archives" (1979–1983).
</item 8>

<item 9>
Kim Edwards
Kim Edwards (born May 4, 1958) is an American author and educator.

 She was born in Killeen, Texas, grew up in the Finger Lakes region of upstate New York, and graduated from Colgate University and The University of Iowa, where
she earned an MFA in fiction and an MA in linguistics.

 She is the author of a story collection, "The Secrets of a Fire King", which was a finalist for the PEN/Hemingway Award; her stories have been published in
"The Paris Review, Story, Ploughshares, Zoetrope", and many other periodicals.

 She has received many awards for the short story as well, including a Pushcart Prize, the National Magazine Award, the Nelson Algren Award, and inclusion in
both "The Best American Short Stories" and the Symphony Space program ‘Selected Shorts.’

 She is the recipient of a Whiting Writers’ Award, as well as grants from the Pennsylvania and Kentucky Arts Councils, the Kentucky Foundation for Women, and
the National Endowment for the Arts.
</item 9>

<item 10>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 10>

<item 11>
Philip K. Dick
Philip Kindred Dick (December 16, 1928 – March 2, 1982) was an American writer notable for publishing works of science fiction.
</item 11>

<item 12>
Jenny Diski
Jenny Diski FRSL (née Simmonds; 8 July 1947 – 28 April 2016) was an English writer.

 She had a troubled childhood, but was rescued by the older novelist Doris Lessing; she lived in Lessing's house for four years.

 Diski was educated at University College London, and worked as a teacher during the 1970s and early 1980s.
</item 12>

<item 13>
Philip K. Dick Award
The Philip K. Dick Award is a science fiction award given annually at Norwescon sponsored by the Philadelphia Science Fiction Society and (since 2005) supported
by the Philip K. Dick Trust, and named after science fiction and fantasy writer Philip K. Dick.

 It has been awarded since 1983, the year after Dick's death.

 Works that have received the award are identified on their covers as "Best Original SF Paperback".

 They are awarded to the best original paperback published each year in the US.
</item 13>

<item 14>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 14>

<item 15>
The Good Terrorist
The Good Terrorist is a 1985 political novel written by the British novelist Doris Lessing.

 It was first published in September that year by Jonathan Cape in the United Kingdom and by Alfred A. Knopf in the United States.

 The book's protagonist is the naïve drifter Alice, who squats with a group of radicals in London and is drawn into their terrorist activities.
</item 15>

<item 16>
The Father-Thing (collection)
The Father-Thing is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1989 and reprints Volume III of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 Many of the stories had originally appeared in the magazines "If", "Science Fiction Adventures", "Science Fiction Stories", "Orbit", "Fantasy and Science
Fiction", "Imagination", "Future", "Galaxy Science Fiction", "Beyond Fantasy Fiction", "Satellite", "Science Fiction Quarterly" and "Imaginative Tales".
</item 16>

<item 17>
The Days of Perky Pat (collection)
The Days of Perky Pat is a collection of science fiction stories by American writer Philip K. Dick.

 It was first published by Gollancz in 1990 and reprints Volume IV of "The Collected Stories of Philip K. Dick".

 It had not previously been published as a stand-alone volume.

 The stories had originally appeared in the magazines "Galaxy Science Fiction", "Science Fiction Stories", "If", "Fantastic Universe", "Fantasy and Science
Fiction", "Fantastic", "Worlds of Tomorrow", "Escapade" and "Amazing Stories".
</item 17>

<item 18>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 18>

<item 19>
The Mold of Yancy
"The Mold of Yancy" is a science fiction short story by American writer Philip K. Dick, first published in 1955.

 It is published in volume four of "The Collected Stories of Philip K. Dick", The Days of Perky Pat.
</item 19>

<item 20>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 20>
=== END ITEM id=806a9a17174cffe9 ===

=== ITEM id=5bf578864e25d5ca ===
Gold sentences and facts:
Sentence 0: Ruggero Deodato (born 7 May 1939) is an Italian film director, screenwriter, and actor.
  Fact 0.0: Ruggero Deodato was born on 7 May 1939.
  Fact 0.1: Ruggero Deodato is an Italian film director.
  Fact 0.2: Ruggero Deodato is an Italian screenwriter.
  Fact 0.3: Ruggero Deodato is an Italian actor.
Sentence 1: Alejandro Springall is a Mexican film director and producer.
  Fact 1.0: Alejandro Springall is a Mexican film director.
  Fact 1.1: Alejandro Springall is a Mexican producer.

Retrieved items:
<item 1>
Victor Salva
Victor Ronald Salva (born March 29, 1958) is an American film director and screenwriter.

 He directed the films "Powder" (1995) and "Jeepers Creepers" (2001).

 The latter of these has been expanded into a franchise with two sequels that he has also directed.
</item 1>

<item 2>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 2>

<item 3>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 3>

<item 4>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 4>

<item 5>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 5>

<item 6>
Concorde Affaire '79
Concorde Affaire '79 (1979) (Italian: "Affare Concorde" ), also known as The Concorde Affair, is an Italian action thriller directed by Ruggero Deodato and
written by Ernesto Gastaldi and Renzo Genta.

 Released in the same year as "The Concorde ... Airport '79" and featuring actor Joseph Cotten, who appeared in "Airport '77", the film was an attempt by
producers to take advantage of the success of the "Airport" film franchise of the 1970s.
</item 6>

<item 7>
No eres tú, soy yo
No eres tú, soy yo (English: It's not you, it's me ) is a 2010 Mexican romantic comedy directed by Alejandro Springall starring Eugenio Derbez, Alejandra Barros
and Martina García and based on the Argentinean film "No sos vos, soy yo" (2004), written by Juan Taratuto.

 It was produced by Matthias Eherenberg and filmed in Mexico City.
</item 7>

<item 8>
Ruggero Deodato
Ruggero Deodato (born 7 May 1939) is an Italian film director, screenwriter, and actor.
</item 8>

<item 9>
Dropout (1970 film)
Dropout is a 1970 Italian romantic drama directed by Tinto Brass.

 It stars real-life couple, Franco Nero and Vanessa Redgrave.

 They also worked with Brass a year later on the drama, "La vacanza".

 "Dropout" was released in France on December 18, 1970, followed by a theatrical release in Italy on February 22, 1971.
</item 9>

<item 10>
Antonio De Carlo
Antonio De Carlo, born (1967--) 4, 1967 (age 50 ) in Tijuana, Baja California, Mexico, is a Mexican actor also known as Antonio in the late 1980s and early
1990s.

 He won an Emmy Award in 2005-2006.

 He is president and founder of the "Fundación Cultura Sin Fronteras AC".

 After twelve years out of show business, in 2012 he returned to the soap operas performing "Magic Dragon" one of the main characters for "Miss XV", a
co-production from Televisa México and Nickelodeon directed and produced by Pedro Damian.

 He is also part of the cast of "Muchacha Italiana Viene a Casarse", directed by Pedro Damian (Televisa, México).
</item 10>

<item 11>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 11>

<item 12>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 12>

<item 13>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 13>

<item 14>
Vito (film)
Vito is a 2011 documentary produced and directed by Jeffrey Schwarz of the Los Angeles-based production company Automat Pictures.

 The film documents the life of Vito Russo, gay activist, film scholar, and author of "The Celluloid Closet".
</item 14>

<item 15>
Cannibal Holocaust
Cannibal Holocaust is a 1980 Italian cannibal horror film directed by Ruggero Deodato from a screenplay by Gianfranco Clerici.

 It stars Carl Gabriel Yorke, Robert Kerman, Francesca Ciardi, Perry Pirkanen, and Luca Barbareschi.

 Influenced by the works of Mondo director Gualtiero Jacopetti, the film was inspired by Italian media reporting of Red Brigade terrorism.

 The coverage included news reports Deodato believed to be staged, an idea which became an integral aspect of the film's story.

 "Cannibal Holocaust" was filmed primarily in the Amazon rainforest of Colombia with indigenous tribes interacting with American and Italian actors.
</item 15>

<item 16>
Alejandro Springall
Alejandro Springall is a Mexican film director and producer.
</item 16>

<item 17>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 17>

<item 18>
Tinto Brass
Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.

 In the 1960s and 1970s, he directed many critically acclaimed avant-garde films of various genres.

 Today, he is mainly known for his later work in the erotic genre, with films such as "Caligula", "Così fan tutte" (released under the English title "All Ladies
Do It"), "Paprika", "Monella" ("Frivolous Lola") and "Trasgredire".
</item 18>

<item 19>
Hercules, Prisoner of Evil
Hercules, Prisoner of Evil (Italian: "Ursus il terrore dei Kirghisi" , 'Ursus, Terror of the Kirghiz' ) is a 1964 Italian "peplum" film directed by Antonio
Margheriti and an uncredited Ruggero Deodato.

 Deodato, the official assistant director, replaced Margheriti as he was busy with the completion of the film "The Fall of Rome".

 Deodato actually directed most of the film in actuality but Margheriti was credited as the director.

 The film is filled with a variety of horrific themes and elements, featuring a killer werewolf, and is as much a horror film as it is a peplum.
</item 19>

<item 20>
Body Count (1987 film)
Body Count (released in Italy as Camping del Terrore/ Camping Terror) is a 1986 slasher film directed by Ruggero Deodato.

 It was released in Germany as "Body Count: Die Mathematik des Schreckens", and in Denmark as "Shamen".
</item 20>
=== END ITEM id=5bf578864e25d5ca ===
