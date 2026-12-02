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

=== ITEM id=80989baec7fba58a ===
Gold sentences and facts:
Sentence 0: Place Actor / Actress Episodes Finals Total score ( 175 ) 3 - 4 5 - 6 7 - 8 9 - 10 11 - 12 13 - 14 15 - 16 17 - 18 19 - 20 21 - 22 23 - 24 25 - 26 Aman Gandotra 8 12 14 14 7 + 3 = 10 9 + 3 = 12 10 + 3 = 13 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 4 = 14 Winner 141 Natasha Bharadwaj 9 18 14 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Winner 166 2 / 3 Finalists Aashish Mehrotra 8 16 18 20 8 + 4 = 12 10 + 4 = 14 8 + 4 = 12 10 + 4 = 14 10 + 5 = 15 8 + 5 = 13 10 + 4 = 14 Runner up 156 Shruti Sharma 9 18 19 18 10 + 5 = 15 10 + 4 = 14 10 + 4 = 14 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Runner up 166 Harshvardhan Deo NOT IN COMPETITION Debut 8 + 4 = 12 10 + 4 = 14 10 + 4 = 14 10 + 4 = 14 Runner up 54 Naina Singh 7 15 15 18 10 + 4 = 14 7 + 3 = 10 8 + 4 = 12 10 + 4 = 14 8 + 5 = 13 10 + 5 = 15 10 + 4 = 14 Runner up 147 Semifinalists Ansh Bagri 10 19 18 17 10 + 4 = 14 7 + 4 = 11 8 + 4 = 12 8 + 4 = 12 10 + 5 = 15 10 + 5 = 15 8 + 4 = 12 ELIMINATED 155 Lekha Prajapati 7 16 16 16 8 + 4 = 12 8 + 4 = 12 8 + 4 = 12 9 + 4 = 13 10 + 4 = 14 10 + 5 = 15 10 + 4 = 14 ELIMINATED 147 5 Shariq Nanda 9 16 14 14 10 + 3 = 13 8 + 4 = 12 8 + 3 = 11 10 + 4 = 14 8 + 5 = 13 ELIMINATED 116 Elisha Mayor NOT IN COMPETITION Debut 8 + 4 = 12 8 + 5 = 13 ELIMINATED 25 6 Tapan Singh NOT IN COMPETITION Debut 6 + 3 = 9 ELIMINATED 9 Simran Choudhary NOT IN COMPETITION Debut 8 + 4 = 12 ELIMINATED 12 7 Karan Taluja 7 17 16 16 6 + 3 = 9 8 + 4 = 12 6 + 3 = 9 ELIMINATED 86 Angela Krislinzki 9 18 20 16 8 + 5 = 13 6 + 3 = 9 6 + 3 = 9 ELIMINATED 97 8 Ahmed Masih 8 14 16 18 6 + 3 = 9 6 + 4 = 10 ELIMINATED 75 Kanikka Kapur 10 19 19 19 6 + 3 = 9 6 + 3 = 9 ELIMINATED 97 9 Harshvardhan Ahlawat 7 14 12 13 6 + 3 = 9 ELIMINATED 55 Pranati Rai Prakash 7 13 17 14 6 + 3 = 9 ELIMINATED 60 10 Jash Bahl 10 14 12 ELIMINATED 36 Heli Vyas 6 12 12 ELIMINATED 30 11 Shivank Chaudhary 6 12 ELIMINATED 18 Sahiba Bhasin 7 12 ELIMINATED 19 12 Karanraj Sharma 6 ELIMINATED 6 Laveena Keswani 6 ELIMINATED 6
  Fact 0.0: The table is headed Place, Actor / Actress, Episodes, Finals, and Total score (175), with round columns labeled 3-4 through 25-26.
  Fact 0.1: Aman Gandotra's total score is 141 and he is a Winner.
  Fact 0.2: Natasha Bharadwaj's total score is 166 and she is a Winner.
  Fact 0.3: Aashish Mehrotra is a Finalist with a Runner up placement and a total score of 156.
  Fact 0.4: Shruti Sharma is a Finalist with a Runner up placement and a total score of 166.
  Fact 0.5: Harshvardhan Deo was not in the competition and made a Debut, with a Runner up placement and a total score of 54.
  Fact 0.6: Naina Singh is a Finalist with a Runner up placement and a total score of 147.
  Fact 0.7: Ansh Bagri is a Semifinalist who was ELIMINATED with a total score of 155.
  Fact 0.8: Lekha Prajapati is a Semifinalist who was ELIMINATED with a total score of 147.
  Fact 0.9: Shariq Nanda was ELIMINATED with a total score of 116.
  Fact 0.10: Elisha Mayor was not in the competition, made a Debut, was ELIMINATED, and has a total score of 25.
  Fact 0.11: Tapan Singh was not in the competition, made a Debut, was ELIMINATED, and has a total score of 9.
  Fact 0.12: Simran Choudhary was not in the competition, made a Debut, was ELIMINATED, and has a total score of 12.
  Fact 0.13: Karan Taluja was ELIMINATED with a total score of 86.
  Fact 0.14: Angela Krislinzki was ELIMINATED with a total score of 97.
  Fact 0.15: Ahmed Masih was ELIMINATED with a total score of 75.
  Fact 0.16: Kanikka Kapur was ELIMINATED with a total score of 97.
  Fact 0.17: Harshvardhan Ahlawat was ELIMINATED with a total score of 55.
  Fact 0.18: Pranati Rai Prakash was ELIMINATED with a total score of 60.
  Fact 0.19: Jash Bahl was ELIMINATED with a total score of 36.
  Fact 0.20: Heli Vyas was ELIMINATED with a total score of 30.
  Fact 0.21: Shivank Chaudhary was ELIMINATED with a total score of 18.
  Fact 0.22: Sahiba Bhasin was ELIMINATED with a total score of 19.
  Fact 0.23: Karanraj Sharma was ELIMINATED with a total score of 6.
  Fact 0.24: Laveena Keswani was ELIMINATED with a total score of 6.
Sentence 1: India 's Next Superstars is a talent - searcher Indian reality show , which premiered on Star Plus and is streamed on Hotstar . Karan Johar and Rohit Shetty are the judges for the show . Aman Gandotra and Natasha Bharadwaj are declared winners of 2018 season , alongside Shruti Sharma who won a ' Special Mention ' award . Runners up in the male category were Aashish Mehrotra and Harshvardhan Deo and in the female category were Naina Singh and Shruti Sharma .
  Fact 1.0: India's Next Superstars is an Indian talent-searcher reality show.
  Fact 1.1: India's Next Superstars premiered on Star Plus.
  Fact 1.2: India's Next Superstars is streamed on Hotstar.
  Fact 1.3: Karan Johar and Rohit Shetty are the judges for India's Next Superstars.
  Fact 1.4: Aman Gandotra and Natasha Bharadwaj are declared winners of the 2018 season.
  Fact 1.5: Shruti Sharma is declared a winner of the 2018 season alongside Aman Gandotra and Natasha Bharadwaj.
  Fact 1.6: Shruti Sharma won a 'Special Mention' award.
  Fact 1.7: Aashish Mehrotra and Harshvardhan Deo were the runners up in the male category.
  Fact 1.8: Naina Singh and Shruti Sharma were the runners up in the female category.

Retrieved items:
<item 1>
India's Next Superstars
The episode started with some blockbuster songs of Sridevi . Her recent death had caused a huge vacuum in the industry . There were four wild card entries today
- Harshvardhan Deo , Elisha Mayor , Tapan Singh , Simran Choudhary . Top ten finalists for this show performed in this episode and episode 16 . Gandotra and
Sharma presented another comedy act based on ghosts . The audience loved the performance and Shetty stated that Gandotra 's comic timing is great . Gandotra
mentioned that he was not aware of his talents as a good comedian . Shetty had given the tag of Lady Govinda and today she has again proven him right . They
danced to the tunes of the popular song ' ' Party with the Bhootnath ' ' and it was extremely hilarious . He scored perfect ten and Sharma scored the same for
this act . Sharma had gone to her hometown Lucknow , and she received a grand welcome from the residents there . She had got sweets for everyone on the set .
The hosts asked the contestants about their experience when the wild card entries came in the pathshala .
</item 1>

<item 2>
India's Next Superstars
All the kids got very good comments from the judges . Vali was the lowest scorer among the male contestants . Kapur and Krislinzki were the lowest scorers among
the female contestants . Finally Vali and Kapur were eliminated . Vali stated that he feels relaxed now . He shared his story that last year he had gone for an
audition for Johar 's movie ' ' Student of the Year part 2 ' ' and he thought he was good , and was expecting to bag the role . Now after spending so many days
in the academy , he has realized his areas of improvements . Also he managed to steal 35 minutes of Johar 's time while presenting his acts . Johar invited him
to come and have a cup of coffee with him in his office . He thanked Shetty for inspiring him . Kapur stated that when you try and fail , you fall forward , not
backward . Episode 15 This episode which was aired on 03 Mar 2018 ( Saturday ) and the theme of this evening was ' ' Costume Drama ' ' . The episode started
with some blockbuster songs of Sridevi .
</item 2>

<item 3>
India's Next Superstars
The contestants and judges were asked about their definition of love . Prakash , Singh and Bharadwaj were called on stage by Shetty and they were asked to
choose three guys . Gandotra , Ahlawat and Vali were asked to pair up with the ladies and dance with a prop ( Orange ) . This was a close dance and Singh and
Gandotra won the contest . The fun quotient was enjoyed by the rest of the contestants a lot . Sharma was the spotlight winner of this week and she portrayed
the life of warrior queen Rani Lakshmibai . This power packed performance was loved by everyone . Shetty stated that he felt that he is watching a play on the
stage . The difficulties of holding a baby and doing a sword fight was narrated by Sharma . She got a score of nineteen . It was also informed that she was the
captain in the academy and she handled the ' ' Roudra Ras ' ' ( anger ) very well . ' ' Ek tarfa pyar ki taaqat hi kuch aur hoti hai ' ' ( One sided love has a
lot of power ) was the dialogue for the third act .
</item 3>

<item 4>
India's Next Superstars
of seasons No. of episodes INS : 25 ( as of 7 April 2018 ) INS Pathshala : 60 ( as of 6 April 2018 ) Production Running time 1 hr 30 mins Production company ( s
) Dharma Productions Endemol Shine India Distributor Star India Release Original network STAR Plus Picture format 720p SDTV 1080p HDTV Original release 13
January ( 2018 - 01 - 13 ) -- 8 April 2018 External links Hotstar India 's Next Superstars is a talent - searcher Indian reality show , which premiered on Star
Plus and is streamed on Hotstar . Karan Johar and Rohit Shetty are the judges for the show . Aman Gandotra and Natasha Bharadwaj are declared winners of 2018
season , alongside Shruti Sharma who won a ' Special Mention ' award . Runners up in the male category were Aashish Mehrotra and Harshvardhan Deo and in the
female category were Naina Singh and Shruti Sharma .
</item 4>

<item 5>
India's Next Superstars
They asked quite a few questions to the renowned directors pointing out the flaws in their films . The contestants entered the show dancing on the popular song
' ' Swag se karenge sabka swagat ' ' from Tiger Zinda Hai along with the participant kids . In the first act of the evening , Gandotra played the role of Salim
Jahangir , and Bharadwaj played the role of Anarkali . The child actor Kartikey Raj played the role of Salim 's father Akbar . The comic timing of all the
actors made the act great and the dance ' ' chod chad ke apne Salim ki gali , anarkali disco chali ' ' added extra fun to the act . Shetty was very happy with
the performance and stated that Gandotra involved the rest of the contestants and audience in this act . Both the judges agreed that he was the heart of the act
. Gandotra scored a high nine and Bharadwaj scored perfect ten . The second act the evening was presented by Taluja and Prajapati and the child actor who
supported them was Twinkle Sharma .
</item 5>

<item 6>
India's Next Superstars
The fourth act of the evening had the strong message of inter-caste marriages , and how they are perceived in India . Delhi 's baby doll Kapur played the role
of a Muslim girl , and Vali that of a Hindu boy . Both of them were in love ; however , their families did not approve of it . The soulful performance moved the
audience and judges alike and Johar stated that it 's difficult to give comments immediately after such intense acts . Vali scored fourteen and Kapur scored a
high nineteen . The hosts played a weird game of ' ' yes / no ' ' with the judges and special guest Ranaut and Johar confessed that he has stolen toiletries
from hotel rooms . He also confessed that once he had stolen a pillow too . Ranaut was asked about her plans of marriage to which she stated that everyone will
get to know about it , as everything about her personal life comes up on the newspapers . Ranaut left the contestants with some motivating words , and stated
that she would like to meet them again soon . Choudhary and Bhasin were eliminated from the academy .
</item 6>

<item 7>
India's Next Superstars
The judges stated that they liked the performance of the girls more than that of the boys . Bagri who was the winner of the spotlight challenge depicted the
life of ace cricketer Yuvraj Singh very successfully on stage . The roars and clapping from the audience clearly showed how much they appreciated this act . The
tragic portion of the act when Singh was battling with cancer brought tears to the eyes of many . Shetty was very impressed with the performance , and mentioned
that it 's good that he did n't try to copy Singh , it would have looked comic . Bagri talked about the battle his father had to fight when he was detected with
cancer . The final score for this act was a perfect ten . Kapur and Ahlawat presented a sweet act based on Karva Chauth . The judges liked the way Ahlawat
picked up the Hariyanvi dialect and gave him a score of six . They pointed out the areas of improvement for him . This was the lowest score for the evening
which later created Ahlawat 's exit . Kapur scored six for the act too .
</item 7>

<item 8>
India's Next Superstars
Ace director and producer Karan Johar along with Rohit Shetty who is known for directing blockbuster movies started the show with a bang . The hosts of the show
were two popular faces of the entertainment industry Karan Wahi and Rithvik Dhanjani . Priyanka enters the stage citing a short poem ( Shayari ) Urdu Poetry --
' ' Jo desh ka guroor ban jaye , andhere mein noor ban jaye , jiski kasmein khakar mar mite janta , wohi hota hai ek asli superstar . ' ' It can be translated
as - ' ' Anyone who aspires to be a superstar becomes a pride of the nation and a shining light in the darkness . S / he reaches a stage of respect when the
common man starts worshipping him / her . ' ' And then she performed a sizzling number ' ' Desi Girl ' ' from her super hit movie Dostana . She lovingly tells
that Karan Johar 's Dharma ( religion ) and Karma ( work ) , both are films , and Rohit Shetty 's name has ' ' hit ' ' hidden in it .
</item 8>

<item 9>
India's Next Superstars
Next came Gandotra , who stated that he does not like to talk about his capabilities , he just wants to mesmerize everyone with his killing look . He is from
Jaipur and the rest of the contestants were truly impressed with his introduction . Taluja , the fifth contestant stated ' ' Dil mein junoon , aankhon mein
sapne liye , aaya hoon main yahan , banane ek mukaam apne liye , dilli se hoon , apke dilon mein basna chahta hoon , naam hai mera Karan Taluja , bas ab is naam
ki ek pehchan banana chahta hoon . ' ' It means that , ' ' I have come from Delhi with a lot of dreams in my eyes and I want to leave a mark in your hearts . '
' Krislinzki looked smoking hot in a scarlet evening gown and introduced herself as a Mumbaikar . She mentioned that she has worked in some South Indian movies
and ad films and now has come here to become a superstar . She ended her introduction with the famous dialogue of Dabangg , ' ' Swagat nahin karoge hamara ? '
</item 9>

<item 10>
India's Next Superstars
Gandotra was impressed with the wigs and the earrings which were given to them along with the costumes to make their acts look perfect . References ( edit )
Jump up ^ `` Karan Johar , Rohit Shetty to judge a new talent show '' . DNA . Chaya Unnikrishnan . Retrieved November 3 , 2017 . Jump up ^ `` Masaba Gupta
designs Karan Johar 's outfits for India 's Next Superstars '' . Firstpost . IANS . Retrieved November 16 , 2017 . Jump up ^ `` Exclusive Aman Gandotra ,
Natasha Bharadwaj and Shruti Sharma were declared winners of India 's Next Superstars '' . The Indian Express . 2018 - 04 - 07 . Retrieved 2018 - 04 - 08 .
</item 10>

<item 11>
India's Next Superstars
14 14 7 + 3 = 10 9 + 3 = 12 10 + 3 = 13 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 4 = 14 Winner 141 Natasha Bharadwaj 9 18 14 15 10 + 5 = 15 10 + 5 = 15 10 + 5 =
15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Winner 166 2 / 3 Finalists Aashish Mehrotra 8 16 18 20 8 + 4 = 12 10 + 4 = 14 8 + 4 = 12 10 + 4 = 14 10 + 5 =
15 8 + 5 = 13 10 + 4 = 14 Runner up 156 Shruti Sharma 9 18 19 18 10 + 5 = 15 10 + 4 = 14 10 + 4 =
</item 11>

<item 12>
India's Next Superstars
Contents ( hide ) 1 Concept 2 Contestants 3 Guest appearance 4 Scoring chart 5 Synopsis of Episodes 6 Lights Camera Superstar cocktails 7 Superstars Ki
Paathshaala 8 References 9 External links Concept ( edit ) The new talent hunt show of Karan Johar and Rohit Shetty is concerned , ten males and ten females
will be living under one roof , and every day they will be assigned for tasks and will be judged on the basis of their performances . Additionally , two more
males and females , will join the competition as Wild - Cards . The two winners will be rewarded with a three - film deal with Dharma Productions house .
Contestants ( edit ) BOYS Names Notes Aashish Mehrotra RUNNER UP Ahmed Masih ELIMINATED ON 25 FEBRUARY 2018 Aman Gandotra WINNER Ansh Bagri SEMIFINALIST ;
</item 12>

<item 13>
India's Next Superstars
Retrieved 2018 - 04 - 08 . External links ( edit ) India 's Next Superstars Streaming on Hotstar Current broadcasts on Star Plus Currently broadcast Primetime
soap opera Har Shaakh Pe Ullu Baithaa Hai Ikyawann Ishqbaaaz Kullfi Kumarr Bajewala Naamkarann Tu Sooraj , Main Saanjh Piyaji Yeh Hai Mohabbatein Yeh Rishta Kya
Kehlata Hai Weekend Khichdi Reality television shows in India Adventure Fear Factor India ( Fear Factor : Khatron Ke Khiladi ) Survivor India Roadies Comedy
Comedy Circus Comedy Nights Bachao Comedy Nights Live Comedy Nights with Kapil Majaa Talkies Comedy Superstars Laugh India Laugh Lunars Comedy Express Mirakkel
The Great Indian Laughter Challenge The Kapil Sharma Show Dance D 4 Dance Dance Bangla Dance Dance India Dance Dance Plus Dance Champions Jhalak Dikhhla Jaa
Jodi Number One Just Dance Nach Baliye Dating MTV Splitsvilla Power Couple Food Dhe Chef Foodistan MasterChef India Kitchen Champion Game 10 Ka Dum Deal Ya No
Deal India Poochega Sabse Shaana Kaun ?
</item 13>

<item 14>
India's Next Superstars
India 's next Superstars - Wikipedia India 's next Superstars Jump to : navigation , search This article may require copy editing for MOS issues (
Capitalization , bold , etc . ) . You can assist by editing it . ( April 2018 ) ( Learn how and when to remove this template message ) India 's Next Superstars
Genre Reality Based on Acting Presented by Rithvik Dhanjani Karan Wahi Judges INS Judges : Rohit Shetty Karan Johar INS Pathshala Judges : Mukesh Chhabra Mahesh
Bhatt Country of origin India No. of seasons No.
</item 14>

<item 15>
India's Next Superstars
wikipedia.org/w/index.php?title=India%27s_Next_Superstars&oldid=837242330 '' Categories : Indian reality television series Indian game shows Hindi - language
television programs 2018 Indian television series debuts Star Plus television series Hidden categories : Wikipedia articles needing copy edit from April 2018
All articles needing copy edit Use dmy dates from November 2017 Use Indian English from November 2017 All Wikipedia articles written in Indian English Pages
using infobox television with alias parameters Talk Contents About Wikipedia বাংলা Edit links This page was last edited on 19 April 2018 , at 16 : 04 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
India's Next Superstars
Episode 25 This episode was aired on 07 Apr 2018 ( Saturday ) . The format of this episode was changed a bit . The contestants were scored on a forty pointer
scale ( ten marks for acting and ten marks for dancing by each judge ) and the scores were put in a secret ballot to be revealed at the end of the show . Shetty
declared that along with the movie contract with Dharma Productions , the contestants will win a cash prize of ten lakh rupees each and a gift hamper from close
up . Also the contestants will have to perform today along with an established actor in the industry . The trophy for the contest was presented to the audience
and Johar talked about the importance of the first award . He talked about the special bond he shares with his first filmfare award . There were audio visual
clippings shown in the background where the contestants talked about their first day in the academy , and how they are feeling now while leaving it . They
talked about the rehearsals , the friendship they shared , the fights they had and all other nostalgic moments .
</item 16>

<item 17>
India's Next Superstars
ELIMINATED ON 18 MARCH 2018 Heli Vyas ELIMINATED ON 4 FEBRUARY 2018 Kanikka Kapur ELIMINATED ON 25 FEBRUARY 2018 Laveena Keswani ELIMINATED ON 21 JANUARY 2018
Lekha Prajapati SEMIFINALIST ; ELIMINATED ON 1 APRIL 2018 Naina Singh RUNNER UP Natasha Bharadwaj WINNER Pranati Rai Prakash ELIMINATED ON 18 FEBRUARY 2018
Sahiba Bhasin ELIMINATED ON 28 JANUARY 2018 Simran Choudhary WILD - CARD ENTRY ON 3 MARCH 2018 ; ELIMINATED ON 11 MARCH 2018 Shruti Sharma 2nd Winner Guest
appearance ( edit ) Episode 1 & 2 - Priyanka Chopra Episode 3 & 4 - Sidharth Malhotra Episode 5 & 6 - Kangana Ranaut Episode 9 & 10 - Kartik Aaryan ,
</item 17>

<item 18>
India's Next Superstars
Episode 23 This episode was aired on 31 Mar 2018 ( Saturday ) . This was the semi-finale weekend . The contestants were mentored by judge Shetty and all the
contestants were very happy . Their performance appeared a notch above their previous ones . Johar and Shetty introduced all the eight semi-finalists and took a
grand entry with them . Sharma and Bharadwaj started the show with a traditional Ghoomar dance performance from the famous movie Padmaavat . The judges
appreciated their performance and mentioned that it looked like two Deepika Padukone are dancing on the stage . This dance form is very difficult to perform
with a pot on the head , and brass plates in hand . The mixed another dance form using elastics giving the feel of dolls dancing with strings ( Kathputli ) . It
had some moves of robotics . Both scored a perfect five . Even when Sharma 's plate fell off , she still maintained her composure . Later Deo and Gandotra were
given the task of doing the same dance after balancing the pots on their head . The comedy made everyone laugh .
</item 18>

<item 19>
India's Next Superstars
Then after some leg pulling , the next set of guests was called in - ' ' Gyancho ' ' baba Aashish and Natasha . Natasha was handcuffed and blind - folded , and
then Karan and Aashish touched her with ice cubes , chocolate sauce , brush , balloon and other stuffs . Then was the turn of Aashish . Both of them sang item
songs like ' ' Oo la la , ' ' ' ' baby doll main sone di , ' ' kaate nahin katte yeh din yeh raat ' ' to make the game seductive . Finally Aashish won the gift
hamper . Episode 10 This episode was telecast on 06 Apr 2018 ( Friday ) on hotstar . The finale episode started with KJo and Rohit Shetty speculating about the
possibilities of different winners of this show . All the technicians were sad because the show was ending and they did n't have the next project in hand .
First set of guests were Harshvardhan , Natasha and Shruti . Karan Wahi showed the superstars their past and future via a Time Machine which was created by him
.
</item 19>

<item 20>
India's Next Superstars
Quizzing in India Sell Me the Answer Thatt Antha Heli Singing Airtel Super Singer Airtel Super Singer Junior Fame Gurukul Idea Star Singer Indian Idol Sa Re Ga
Ma Pa ( Sa Re Ga Ma Pa L'il Champs ) Voice of India Lip Sing Battle Sports Box Cricket League BCL Punjab Zee 20 Cricket League Others Bigg Boss Bigg Boss Bangla
Bigg Boss Tamil Bigg Boss Kannada Bigg Boss Telugu Biggest Loser Jeetega India 's Got Talent Lead India Malayalee House National Bingo Night Sacch Ka Saamna
Defunct Ad Mad Show Antakshari -- The Great Challenge Baazi Kiski Biggest Loser Jeetega Boogie Woogie Champions of the World Dance Premier League Deal Ya No
Deal Fame X Idea Star Singer India 's Magic Star Iss Jungle Se Mujhe Bachao Jo Jeeta Wohi Super Star Junoon Lead India Mastermind India Perfect Bride National
Bingo Night Sawaal Dus Crore Ka Swayamwar Titan Antakshari Zee Cinestars Zor Ka Jhatka Retrieved from `` https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=80989baec7fba58a ===

=== ITEM id=9c7a8a239f7dc90c ===
Gold sentences and facts:
Sentence 0: The University of Arizona (also referred to as U of A, UA, or Arizona) is a public research university in Tucson, Arizona, United States.
  Fact 0.0: The University of Arizona is a public research university.
  Fact 0.1: The University of Arizona is in Tucson, Arizona, United States.
  Fact 0.2: The University of Arizona is also referred to as U of A.
  Fact 0.3: The University of Arizona is also referred to as UA.
  Fact 0.4: The University of Arizona is also referred to as Arizona.
Sentence 1: The Presbyterian University College, Ghana is a partially private & public university located at Abetifi-Kwahu in the Eastern Region of Ghana.
  Fact 1.0: The Presbyterian University College, Ghana is a partially private and public university.
  Fact 1.1: The Presbyterian University College, Ghana is located at Abetifi-Kwahu.
  Fact 1.2: Abetifi-Kwahu is in the Eastern Region of Ghana.
Sentence 2:  It is one of the new universities in Ghana granted accreditation by the National Accreditation Board.
  Fact 2.0: The Presbyterian University College, Ghana is one of the new universities in Ghana.
  Fact 2.1: The Presbyterian University College, Ghana was granted accreditation by the National Accreditation Board.

Retrieved items:
<item 1>
Albanian University in Berat
The University of Berat is a private institution, independent and secular Higher Education, which operates the state fee.

 Licensed by the Council of Ministers, no. 697 dated 18.06.2009, he opened the doors in the academic year 2009- 2010, offering programs in two faculties:
Faculty of Social Sciences Programs in Science Teaching Legal, Political Science and Psychology General Administration and the Faculty of Economics with
Learning programs in Banking and Finance-Business Administration.

 During the first academic year, about 1,000 students attended studies.

 A year later, this new institution offering undergraduate degrees in study programs: Preschool Teacher Education, Primary Education Teacher, English Language,
Nursing, Engineering Computer and Information Technology, thus finalizing the 2010-2011 academic year with the opening of two new faculties: Faculty of Medical
Sciences and the Faculty of Architecture and Inxhinierive.

 Academic Year 2010-2011 finds the University Berat with about 2600 students in the first cycle of study.

 Since the first year of its inception, the institution pointed at the center of academic life, the promotion of intellectual product and melting learning and
research.
</item 1>

<item 2>
University of Arizona
The University of Arizona (also referred to as U of A, UA, or Arizona) is a public research university in Tucson, Arizona, United States.

 Founded in 1885, the UA was the first university in the Arizona Territory.

 The university operates two medical schools (University of Arizona College of Medicine - Tucson and the University of Arizona College of Medicine - Phoenix)
and is affiliated with the region's only academic medical centers (Banner - University Medical Center Tucson and Banner - University Medical Center Phoenix).

 The university is also home to the James E. Rogers College of Law and numerous other nationally ranked graduate and professional schools.

 During the 2016–2017 academic year, there was a total enrollment of 43,625 students, including 34,072 undergraduates The University of Arizona is governed by
the Arizona Board of Regents.

 The University of Arizona is one of the elected members of the Association of American Universities (an organization of North America's premier research
institutions) and is the only representative from the state of Arizona to this group.
</item 2>

<item 3>
Presbyterian University College
The Presbyterian University College, Ghana is a partially private & public university located at Abetifi-Kwahu in the Eastern Region of Ghana.

 It is one of the new universities in Ghana granted accreditation by the National Accreditation Board.

 It was established by the Presbyterian Church of Ghana on 23 November 2003 and inaugurated on 27 March 2004 by the president of Ghana, John Agyekum Kufuor.
</item 3>

<item 4>
Evangelical Presbyterian University College
The Evangelical Presbyterian University College was established in 2008 by the Evangelical Presbyterian Church, Ghana.
</item 4>

<item 5>
Lydia Patterson Institute
Lydia Patterson Institute is a Methodist Christian college-preparatory school located in El Paso, Texas, United States.

 Founded in 1913, it offers programs for Spanish-speaking children, primarily from Juarez, to attend high school in the United States and attend an American
undergraduate university.

 All high school classes are taught in English, and the school is accredited by the Southern Association of Colleges and Schools.
</item 5>

<item 6>
Mirpur University of Science and Technology
Mirpur University of Science & Technology (میرپور یونیورسٹی براۓ سائنس اور ٹیکنولوجی) (MUST) was formerly a constituent college of University of Azad Jammu and
Kashmir as University College of Engineering & Technology Mirpur (UCET Mirpur).

 It is a state university and the President of Azad Jammu & Kashmir is the Chancellor of the university.

 The Vice-Chancellor is the executive head and manages the university functions.
</item 6>

<item 7>
Tunku Abdul Rahman University College
Tunku Abdul Rahman University College, abbreviated as TAR UC, is a non-profit, comprehensive, private university college in Malaysia.

 Named after the first Prime Minister of Malaysia, YTM Tunku Abdul Rahman Putra Al-Haj, the institution was founded in 1969 as Tunku Abdul Rahman College or TAR
College then by the Malaysian Chinese Association (MCA).

 In 2013, the college was upgraded to a university college.

 TAR UC is one of the prestigious private university college in Malaysia, renowned for its accounting programme.
</item 7>

<item 8>
Gorgias Press
Gorgias Press is an academic publisher of books and journals covering a range of religious and language studies that include Syriac language, Eastern
Christianity, Ancient Near East, Arabic and Islam, Early Christianity, Judaism, and more.

 Gorgias Press was founded in 2001 by George Kiraz, and is based in Piscataway, New Jersey.

 Authors include Sebastian Brock, Clinton Bennett, David C. Parker, Andrei Orlov, Iain Torrance, Philip Khuri Hitti, George Percy Badger, Ignatius Zakka I Iwas,
Ignatius Afram I Barsoum, Ignatius Elias III, Carl Brockelmann, Aziz Suryal Atiya, and William Hatch.
</item 8>

<item 9>
Syracuse Triad
The Syracuse Triad is the name given to the three women's sororities founded at Syracuse University.

 Alpha Phi was founded first in 1872 by 10 of the original 20 women admitted into Syracuse University.

 Gamma Phi Beta came along two years later in 1874 and with it came the term "sorority," which was coined at the time of its founding.

 (Prior to that, women's Greek-letter organizations used the term "women's fraternity," since no more appropriate term existed.)

 Alpha Gamma Delta completed the triad in 1904.
</item 9>

<item 10>
Commonwealth System of Higher Education
The Commonwealth System of Higher Education is a statutory designation by the Commonwealth of Pennsylvania that confers "state-related" status on four
universities located within the state.

 The designation establishes the schools as an "instrumentality of the commonwealth" and provides each university with annual, non-preferred financial
appropriations in exchange offering tuition discounts to students that are residents of Pennsylvania and a minority state-representation on each school's board
of trustees.

 Legally, however, the universities remain separate and private entities, operating under their own charters, governed by independent boards of trustees, and
with its assets under their own ownership and control thereby retaining much of the freedom and individuality of private institutions, both administratively and
academically.

 It is the only public-private hybrid system of higher education in the United States that is so construed, although Cornell University, the University of
Delaware, and Rutgers University represent alternative types of public-private university hybrids.
</item 10>

<item 11>
Richard W. Aldrich
Richard Warren Aldrich is an American neuroscientist who is currently the Karl Folkers Chair of Interdisciplinary Medical Research and Professor of Neurobiology
in the School of Biological Sciences at the University of Texas.

 Graduating from the University of Arizona with a BS in Biological Sciences (1975), Aldrich went on to earn a Ph. D. in Neuroscience from Stanford University
(1980).

 After completing a post-doctoral fellowship in physiology at Yale University under the direction of W. Knox Chandler and Charles F. Stevens, Aldrich was hired
to teach at Yale, instructing in the Department of Molecular Neurobiology.

 In 1985, Aldrich returned to Stanford to teach neurobiology and physiology, eventually serving as Chair of the Department of Molecular and Cellular Physiology
from 2001 to 2004.

 He was an Investigator in the Howard Hughes Medical Institute from 1990 until 2006.

 Aldrich's research has focused on the "molecular mechanisms of ion channel function and their role in electrical signaling."

 Aldrich has served as the President of the Society of General Physiologists and the Biophysical Society.
</item 11>

<item 12>
Trinity University (Texas)
Trinity University is a private liberal arts college in San Antonio, Texas.

 Founded in 1869, its campus is located in the Monte Vista Historic District adjacent to Brackenridge Park.

 The campus is three miles north of downtown San Antonio and the River Walk and six miles south of the San Antonio International Airport.

 The student body consists of approximately 2,300 undergraduate and 200 graduate students.

 Trinity offers 42 majors and 57 minors among 6 degree programs and has an endowment of $1.1 billion, the 85th largest in the country, which permits it to
provide resources typically associated with much larger colleges and universities.
</item 12>

<item 13>
Alpha Gamma
Alpha Gamma (ΑΓ) was an American collegiate fraternity.

 It was founded at Cumberland University in Lebanon, Tennessee in 1867.

 About 21 chapters developed, with prominent chapters at Washington & Jefferson College, Trinity University, Mercersburg College, Southwestern Presbyterian
University, Cumberland University, and the West Virginia University.

 The fraternity's badge consisted of a golden shield with a globe, six stars, and a pennant with "ΑΓ."
</item 13>

<item 14>
Sanders–Brown Center on Aging
The Sanders–Brown Center on Aging at the University of Kentucky in Lexington, Kentucky, is responsible for research, education and service programs in aging.

 The program was founded in 1963 with the creation of the Council on Aging.

 In 1972, a grant from the Eleanor and John Y. Brown Jr., Foundation led to the construction of the current facility.

 The center was named for the Browns and his then-business partner, (Col.) Harlan Sanders.

 The four-story brick and concrete structure fronts South Limestone at the edge of the medical campus.

 The complex features 32 research laboratories that employs more than 150.
</item 14>

<item 15>
Mario Martinez (painter)
In 2002 Martinez was one of the first non-Japanese artists to be invited to exhibit at the Contemporary Artists Federation Group Show at the Museum of Modern
Art, Saitama, Japan.

 In 2000, he was a visiting professor of art at the University of Arizona in Tucson, and in 2001 he received the Native Artist in Residence Fellowship from the
National Museum of the American Indian.

 In 2005, Martinez completed a commission for the Heard Museum in Phoenix, Arizona; a 22-foot mural called "Sonoran Desert: Yaqui Home" as part of "Home: Desert
Peoples in the Southwest" exhibition.

 Martinez will be featured in a solo exhibition at Mesa Contemporary Arts in Mesa, Arizona opening September 10, 2010.
</item 15>

<item 16>
Falmouth University
Falmouth University (Cornish: Pennskol Aberfala ) is a specialist University for the creative industries based in Falmouth and Penryn, Cornwall, England.

 Founded in 1902, it had previously been the Falmouth School of Art, Falmouth College of Art and Design and then Falmouth College of Arts until it received
taught degree-awarding powers, and the right to use the title "University College", in March 2005.

 In April 2008, University College Falmouth merged with Dartington College of Arts, adding a range of Performance courses to its portfolio.

 On 27 November 2012, a communication was released to the staff and students and local press that 'University College Falmouth is to be granted full university
status in a move that will further its ambition to become one of the top five arts universities in the world.'

 On 9 December 2012, the University College was officially granted full university status by the Privy Council.

 Falmouth University was judged by The Sunday Times to be the UK’s top arts university from 2015-2017.
</item 16>

<item 17>
Aaron McCreary
Aaron Monroe "Mac" McCreary (September 15, 1892 – ?)

 was an American football, basketball, and baseball player, coach, and college athletics administrator.

 He served as the head football coach at Tempe State Teachers College, known at Arizona State Teachers College by 1929 and now called Arizona State University,
compiling a career college football record of 25–17–4.

 McCreary was also the head basketball coach at Tempe/Arizona State Teachers from 1923 to 1930 and at Arizona State Teacher's College of Flagstaff, now Northern
Arizona University, amassing a career college basketball record of 140–149.

 In addition, he coached baseball at Tempe/Arizona State Teachers (1924–1926, 1928, 1930–1931) and at Arizona State Teacher's Flagstaff in 1959, tallying a
career college baseball mark of 22–56–1.
</item 17>

<item 18>
Prempeh College
Prempeh College is an elite public secondary school for boys located in Kumasi, the capital city of the Ashanti Region, Ghana.

 The school was founded in 1949 by the Asanteman traditional authority, the British Colonial Government, the Methodist Church of Ghana and the Presbyterian
church of Ghana.

 The School is named after King of Ashanti, (Asantehene) Sir Osei Tutu Agyeman Prempeh II, who donated the land on which the school was built.

 It is the oldest government-assisted secondary school for boys in the Ashanti and was modeled on Eton College in England.

.

 The school topped matriculation at the Kwame Nkrumah University of Science and Technology in 2004 with 441 students admitted and in 2012, with 296 students
from the college admitted, and is considered to be one of the best secondary schools in Ghana.

 The School has won the National robotics championships a record three times between 2013 and 2016 and currently is the only school from Africa to have won the
International robofest World Championships.
</item 18>

<item 19>
Lincoln University College, Malaysia
Lincoln University College, Petaling Jaya, Malaysia, was founded in the year in 2002 as Lincoln College and in 2011 Lincoln College was upgraded to Lincoln
University College.

 Lincoln University College is a private institution that provides higher education, approved by the Malaysian Qualifications Agency (MQA, National
Accreditation Board) and the Ministry of Higher Education.

 Situated in the cosmopolitan town of Petaling Jaya, the university college is close to the capital city, Kuala Lumpur.
</item 19>

<item 20>
Albanian University in Berat
Through presentations, research and exchange, the University directs and encourages the identification and development of projects that will once again
consolidate its primary purpose, scientific development, and research toward better quality.
</item 20>
=== END ITEM id=9c7a8a239f7dc90c ===

=== ITEM id=8cef2e7aa521affc ===
Gold sentences and facts:
Sentence 0: Prof. Dr. Ernst Willi Messerschmid (born May 21, 1945) is a German physicist and former astronaut.
  Fact 0.0: Ernst Willi Messerschmid is Prof. Dr.
  Fact 0.1: Ernst Willi Messerschmid was born on May 21, 1945.
  Fact 0.2: Ernst Willi Messerschmid is a German physicist.
  Fact 0.3: Ernst Willi Messerschmid is a former astronaut.
Sentence 1: Philippe Perrin (Colonel, French Air Force) (born January 6, 1963) is a French test pilot and former CNES and European Space Agency astronaut.
  Fact 1.0: Philippe Perrin was born on January 6, 1963.
  Fact 1.1: Philippe Perrin is a Colonel in the French Air Force.
  Fact 1.2: Philippe Perrin is a French test pilot.
  Fact 1.3: Philippe Perrin is a former CNES astronaut.
  Fact 1.4: Philippe Perrin is a former European Space Agency astronaut.

Retrieved items:
<item 1>
Philippe Perrin (artist)
Philippe Perrin, (La Tronche, 10 August 1964) is a French artist and contemporary photographer who lives and works in Paris.
</item 1>

<item 2>
The entries profile Danish popular-science author Tor Nørretranders, who introduced “exformation,” and British science journalist David Bradley. They describe
popular science, the Thomas Merton justice award, Swedish scholar and feminist Ebba Witt-Brattström, children’s series Barna Hedenhös, the Camanachd Cup’s
Albert Smith Medal, illustrator Jenny Nyström, and the historic French journal *Annales de chimie et de physique*. The remaining entries outline Nobel
</item 2>

<item 3>
Ernst Messerschmid
Prof. Dr. Ernst Willi Messerschmid (born May 21, 1945) is a German physicist and former astronaut.
</item 3>

<item 4>
Gottlieb Muffat
Gottlieb Muffat (April 1690 – 9 December 1770), son of Georg Muffat, served as "Hofscholar" under Johann Fux in Vienna from 1711 and was appointed to the
position of third court organist at the "Hofkapelle" in 1717.

 He acquired additional duties over time including the instruction of members of the Imperial family, among them the future Empress Maria Theresa.

 He was promoted to second organist in 1729 and first organist upon the accession of Maria Theresa to the throne in 1741.

 He retired from official duties at the court in 1763.
</item 4>

<item 5>
Rolf M. Zinkernagel
Rolf Martin Zinkernagel {'1': ", '2': ", '3': ", '4': "} (born January 6, 1944 in Riehen, Basel-Stadt, Switzerland) is Professor of Experimental Immunology at
the University of Zurich.

 He was awarded the Nobel Prize in Physiology or Medicine in 1996 for the discovery of how the immune system recognizes virus-infected cells.
</item 5>

<item 6>
Jean-Loup Puget
Jean-Loup Puget (born 7 March 1947) is a French astrophysicist.

 His current research interests lie in the Cosmic Microwave Background.

 Jean-Loup Puget and his collaborators reported the first identification of the Cosmic infrared background using COBE data.

 He is also, along with Alain Léger, credited with the origin of the hypothesis that the series of infrared lines observed in numerous astrophysical objects are
caused by emission from polycyclic aromatic hydrocarbons.

 He is currently principal investigator of the HFI module of the Planck space mission.
</item 6>

<item 7>
Émile Verdet
Marcel Émile Verdet (13 March 1824 – 3 June 1866) was a French physicist.

 He worked in magnetism and optics, editing the works of Augustin-Jean Fresnel.

 Verdet did much to champion the early theory of the conservation of energy in France through his editorial supervision of the "Annales de chimie et de
physique".
</item 7>

<item 8>
Philippe Perrin
Philippe Perrin (Colonel, French Air Force) (born January 6, 1963) is a French test pilot and former CNES and European Space Agency astronaut.
</item 8>

<item 9>
Kenneth Hess
Kenneth Lafferty Hess (born January 22, 1953) is an engineer, author, entrepreneur, and philanthropist.

 Hess is founder and president of Science Buddies, a non-profit organization dedicated to furthering science literacy through the creation of free resources and
services for K-12 students, teachers, and families.

 He holds one of the first software patents ever granted and has designed and/or developed dozens of commercial software, content, and Internet products,
including Family Tree Maker, one of the all-time best-selling home software programs.

 Among his awards are a "PC Magazine" Editor's Choice, "PC Magazine" Top 100 Web Site, a Software Publishing Association Codie, and a "Science" Prize for Online
Resources in Education (SPORE).
</item 9>

<item 10>
François Englert
François Baron Englert (] ; born 6 November 1932) is a Belgian theoretical physicist and 2013 Nobel prize laureate (shared with Peter Higgs).

 He is Professor emeritus at the Université libre de Bruxelles (ULB) where he is member of the Service de Physique Théorique.

 He is also a Sackler Professor by Special Appointment in the School of Physics and Astronomy at Tel Aviv University and a member of the Institute for Quantum
Studies at Chapman University in California.

 He was awarded the 2010 J. J. Sakurai Prize for Theoretical Particle Physics (with Gerry Guralnik, C. R. Hagen, Tom Kibble, Peter Higgs, and Robert Brout), the
Wolf Prize in Physics in 2004 (with Brout and Higgs) and the High Energy and Particle Prize of the European Physical Society (with Brout and Higgs) in 1997 for
the mechanism which unifies short and long range interactions by generating massive gauge vector bosons.

 He has made contributions in statistical physics, quantum field theory, cosmology, string theory and supergravity.
</item 10>

<item 11>
Alfred von Arneth
Alfred Ritter von Arneth (10 July 181930 July 1897) was an Austrian historian.

 His principal scholarly work is a ten-volume biography of the Habsburg Empress Maria Theresa, first published in installments from 1863 to 1879 and still
regarded as the standard work on the subject.

 Born at Vienna, he was the son of Joseph Calasanza von Arneth (1791–1863), a well-known historian and archaeologist, who wrote a history of the Austrian Empire
(Vienna, 1827) and several works on numismatics and brother of Doctor Franz Hektor von Arneth (1818–1907).
</item 11>

<item 12>
Serge Haroche
Serge Haroche (born 11 September 1944) is a French physicist who was awarded the 2012 Nobel Prize for Physics jointly with David J. Wineland for
"ground-breaking experimental methods that enable measuring and manipulation of individual quantum systems", a study of the particle of light, the photon.

 This and his other works developed laser spectroscopy.

 Since 2001, Haroche is a Professor at the Collège de France and holds the Chair of Quantum Physics.

 In 1971 he defended his doctoral thesis in physics at the University of Paris VI, his research has been conducted under the direction of Claude
Cohen-Tannoudji.
</item 12>

<item 13>
Franz Josef Och
Franz Josef Och (November 2, 1971) is a German computer scientist.

 He is currently working at Grail (an Illumina company) as Head of Data Science.

 Prior to this he was Chief Data Scientist at Human Longevity Inc., and earlier worked for Google as a Distinguished Research Scientist and head of machine
translation based at Google's Mountain View, California, headquarters south of San Francisco.
</item 13>

<item 14>
Hermann Knoblauch
Karl Hermann Knoblauch (11 April 1820 – 30 June 1895) was a German physicist.

 He is most notable for his studies of radiant heat.

 He was one of the six founding members of the Deutsche Physikalische Gesellschaft at Berlin on 14 January 1845.
</item 14>

<item 15>
Erno S. Daniel
Erno S. Daniel M.D. Ph.D (Born December 15, 1946, Died February 21, 2015) is an internal medicine specialist and author.

 He is of Hungarian descent.

 He has practiced at the Sansum Clinic in Santa Barbara (formerly known as the Santa Barbara Medical Foundation Clinic) since 1978.

 Since that time, he has participated in teaching activities at Santa Barbara's Cottage Hospital, whose internal medicine residency training program is
affiliated with University of Southern California School of Medicine.

 Because of his activities, for a period of time Dr. Daniel held an appointment as Associate Clinical Professor of Medicine at USC.

 He also participated as a lecturer for the Introduction to Medicine course offered by the University of California at Santa Barbara.
</item 15>

<item 16>
Hans Schlegel
Hans Wilhelm Schlegel (Überlingen, 3 August 1951) is a German physicist, an ESA astronaut, and a veteran of two NASA Space Shuttle missions.
</item 16>

<item 17>
Ekhard Salje: Cambridge mineralogist and former Earth Sciences head. Peter Doherty: Australian veterinary immunologist; 1995 Lasker, 1996 medicine Nobel with
Zinkernagel, 1997 Australian of the Year. Antje Boetius: German geomicrobiologist; 2009 Leibniz laureate, studies seabed methane-oxidizing microbes and climate.
Brian Josephson: Welsh physicist; 1973 physics Nobel for the Joseph
</item 17>

<item 18>
Ekhard Salje
Ekhard Karl Hermann Salje, FRS (born 1946) is Professor of Mineralogy and Petrology and former Head of the Department of Earth Sciences, Cambridge University.
</item 18>

<item 19>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 19>

<item 20>
François Englert
He is the recipient of the 2013 Prince of Asturias Award in technical and scientific research, together with Peter Higgs and the CERN.
</item 20>
=== END ITEM id=8cef2e7aa521affc ===

=== ITEM id=83628ed72232a5a6 ===
Gold sentences and facts:
Sentence 0: Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier League , the top flight of English football . Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its current stadium , Old Trafford , in 1910 .
  Fact 0.0: Manchester United Football Club is a professional football club.
  Fact 0.1: Manchester United Football Club is based in Old Trafford, Greater Manchester, England.
  Fact 0.2: Manchester United Football Club competes in the Premier League, the top flight of English football.
  Fact 0.3: Manchester United Football Club is nicknamed "the Red Devils".
  Fact 0.4: Manchester United Football Club was founded as Newton Heath LYR Football Club in 1878.
  Fact 0.5: Manchester United Football Club changed its name to Manchester United in 1902.
  Fact 0.6: Manchester United Football Club moved to its current stadium, Old Trafford, in 1910.

Retrieved items:
<item 1>
Manchester United F.C.
The 1958 Munich air disaster claimed the lives of eight players . In 1968 , under the management of Matt Busby , Manchester United became the first English
football club to win the European Cup . Alex Ferguson won 38 trophies as manager , including 13 Premier League titles , 5 FA Cups and 2 UEFA Champions Leagues ,
between 1986 and 2013 , when he announced his retirement . José Mourinho is the club 's current manager , having been appointed on 27 May 2016 . Manchester
United was the highest - earning football club in the world for 2016 -- 17 , with an annual revenue of € 676.3 million , and the world 's most valuable football
club in 2017 , valued at £ 2.86 billion . As of June 2015 , it is the world 's most valuable football brand , estimated to be worth $1.2 billion .
</item 1>

<item 2>
Manchester United F.C.
The record was pushed steadily upwards before reaching its peak on 31 March 2007 , when 76,098 spectators saw Manchester United beat Blackburn Rovers 4 -- 1 ,
with just 114 seats ( 0.15 per cent of the total capacity of 76,212 ) unoccupied . In 2009 , reorganisation of the seating resulted in a reduction of capacity
by 255 to 75,957 . Manchester United has the second highest average attendance of European football clubs only behind Borussia Dortmund . Support Manchester
United is one of the most popular football clubs in the world , with one of the highest average home attendance in Europe . The club states that its worldwide
fan base includes more than 200 officially recognised branches of the Manchester United Supporters Club ( MUSC ) , in at least 24 countries . The club takes
advantage of this support through its worldwide summer tours . Accountancy firm and sports industry consultants Deloitte estimate that Manchester United has 75
million fans worldwide , while other estimates put this figure closer to 333 million .
</item 2>

<item 3>
Manchester United F.C.
Captain Harry Stafford found four local businessmen , including John Henry Davies ( who became club president ) , each willing to invest £ 500 in return for a
direct interest in running the club and who subsequently changed the name ; on 24 April 1902 , Manchester United was officially born . Under Ernest Mangnall ,
who assumed managerial duties in 1903 , the team finished as Second Division runners - up in 1906 and secured promotion to the First Division , which they won
in 1908 -- the club 's first league title . The following season began with victory in the first ever Charity Shield and ended with the club 's first FA Cup
title . Manchester United won the First Division for the second time in 1911 , but at the end of the following season , Mangnall left the club to join
Manchester City . In 1922 , three years after the resumption of football following the First World War , the club was relegated to the Second Division , where
it remained until regaining promotion in 1925 .
</item 3>

<item 4>
Manchester United F.C.
The club has the third highest social media following in the world among sports teams ( after Barcelona and Real Madrid ) , with over 71 million Facebook fans
as of September 2016 . A 2014 study showed that Manchester United had the loudest fans in the Premier League . Supporters are represented by two independent
bodies ; the Independent Manchester United Supporters ' Association ( IMUSA ) , which maintains close links to the club through the MUFC Fans Forum , and the
Manchester United Supporters ' Trust ( MUST ) . After the Glazer family 's takeover in 2005 , a group of fans formed a splinter club , F.C. United of Manchester
. The West Stand of Old Trafford -- the `` Stretford End '' -- is the home end and the traditional source of the club 's most vocal support . Rivalries Main
articles : Arsenal F.C. -- Manchester United F.C. rivalry , Manchester derby , Liverpool F.C. -- Manchester United F.C. rivalry , and Leeds United F.C. --
Manchester United F.C.
</item 4>

<item 5>
Manchester United F.C.
: Nacional 1989 : Milan 1990 : Milan 1991 : Red Star Belgrade 1992 : São Paulo 1993 : São Paulo 1994 : Vélez Sársfield 1995 : Ajax 1996 : Juventus 1997 :
Borussia Dortmund 1998 : Real Madrid 1999 : Manchester United 2000 : Boca Juniors 2001 : Bayern Munich 2002 : Real Madrid 2003 : Boca Juniors 2004 : Porto FIFA
Club World Cup winners 2000 : Corinthians 2005 : São Paulo 2006 : Internacional 2007 : Milan 2008 : Manchester United 2009 : Barcelona 2010 : Internazionale
2011 : Barcelona 2012 : Corinthians 2013 : Bayern Munich 2014 : Real Madrid 2015 : Barcelona 2016 : Real Madrid 2017 : Real Madrid Football in Greater
Manchester Manchester FA Clubs ( List of ) Premier League & Football League ( tiers 1 -- 4 ) Manchester City Manchester United Bolton Wanderers Bury Oldham
Athletic Rochdale Wigan Athletic None Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.
</item 5>

<item 6>
Manchester United F.C.
These were dismantled in 1987 and replaced by a lighting system embedded in the roof of each stand , which remains in use today . The Taylor Report 's
requirement for an all - seater stadium lowered capacity at Old Trafford to around 44,000 by 1993 . In 1995 , the North Stand was redeveloped into three tiers ,
restoring capacity to approximately 55,000 . At the end of the 1998 -- 99 season , second tiers were added to the East and West Stands , raising capacity to
around 67,000 , and between July 2005 and May 2006 , 8,000 more seats were added via second tiers in the north - west and north - east quadrants . Part of the
new seating was used for the first time on 26 March 2006 , when an attendance of 69,070 became a new Premier League record .
</item 6>

<item 7>
Manchester United F.C.
Newton Heath 's first league match at Bank Street was played against Burnley on 1 September 1893 , when 10,000 people saw Alf Farman score a hat - trick ,
Newton Heath 's only goals in a 3 -- 2 win . The remaining stands were completed for the following league game against Nottingham Forest three weeks later . In
October 1895 , before the visit of Manchester City , the club purchased a 2,000 - capacity stand from the Broughton Rangers rugby league club , and put up
another stand on the `` reserved side '' ( as distinct from the `` popular side '' ) . However , weather restricted the attendance for the Manchester City match
to just 12,000 . When the Bank Street ground was temporarily closed by bailiffs in 1902 , club captain Harry Stafford raised enough money to pay for the club 's
next away game at Bristol City and found a temporary ground at Harpurhey for the next reserves game against Padiham . Following financial investment , new club
president John Henry Davies paid £ 500 for the erection of a new 1,000 - seat stand at Bank Street .
</item 7>

<item 8>
Manchester United F.C.
Manchester United F.C. - Wikipedia Manchester United F.C. Jump to : navigation , search `` MUFC '' and `` Manchester United '' redirect here . For other uses ,
see MUFC ( disambiguation ) . For the basketball team , see Manchester Eagles . Not to be confused with F.C. United of Manchester . Manchester United Full name
Manchester United Football Club Nickname ( s ) The Red Devils Short name MUFC Founded 1878 ; 140 years ago ( 1878 ) , as Newton Heath LYR F.C. 1902 ; 116 years
ago ( 1902 ) , as Manchester United F.C. Ground Old Trafford Ground Capacity 74,994 Owner Manchester United plc ( NYSE : MANU ) Co-chairmen Joel and Avram
Glazer Manager José Mourinho League Premier League 2016 -- 17 Premier League , 6th of 20 Website Club website Home colours Away colours Third colours Current
season Manchester United Football Club is a professional football club based in Old Trafford , Greater Manchester , England , that competes in the Premier
League , the top flight of English football .
</item 8>

<item 9>
Manchester United F.C.
Bombing in the Second World War destroyed much of the stadium ; the central tunnel in the South Stand was all that remained of that quarter . After the war ,
the club received compensation from the War Damage Commission in the amount of £ 22,278 . While reconstruction took place , the team played its `` home '' games
at Manchester City 's Maine Road ground ; Manchester United was charged £ 5,000 per year , plus a nominal percentage of gate receipts . Later improvements
included the addition of roofs , first to the Stretford End and then to the North and East Stands . The roofs were supported by pillars that obstructed many
fans ' views , and they were eventually replaced with a cantilevered structure . The Stretford End was the last stand to receive a cantilevered roof , completed
in time for the 1993 -- 94 season . First used on 25 March 1957 and costing £ 40,000 , four 180 - foot ( 55 m ) pylons were erected , each housing 54 individual
floodlights .
</item 9>

<item 10>
Manchester United F.C.
Kit evolution 1879 -- 1880 , 1896 -- 1902 1880 -- 1887 1887 -- 1893 1893 -- 1894 1894 -- 1896 1902 -- 1920 , 1921 -- 1922 , 1927 -- 1934 , 1934 -- 1960 , 1971
-- present 1920 -- 1921 , 1963 -- 1971 1922 -- 1927 1934 1960 -- 1963 ( 1997 -- present ) Notes ^ Since 1997 this combination is primarily used in domestic
competitions and friendlies . ^ Since 1997 this combination is primarily used in European and international competitions . Grounds Old Trafford after its
expansion completed in 2006 Newton Heath initially played on a field on North Road , close to the railway yard ; the original capacity was about 12,000 , but
club officials deemed the facilities inadequate for a club hoping to join The Football League .
</item 10>

<item 11>
Manchester United F.C.
Some expansion took place in 1887 , and in 1891 , Newton Heath used its minimal financial reserves to purchase two grandstands , each able to hold 1,000
spectators . Although attendances were not recorded for many of the earliest matches at North Road , the highest documented attendance was approximately 15,000
for a First Division match against Sunderland on 4 March 1893 . A similar attendance was also recorded for a friendly match against Gorton Villa on 5 September
1889 . In June 1893 , after the club was evicted from North Road by its owners , Manchester Deans and Canons , who felt it was inappropriate for the club to
charge an entry fee to the ground , secretary A.H. Albut procured the use of the Bank Street ground in Clayton . It initially had no stands , by the start of
the 1893 -- 94 season , two had been built ; one spanning the full length of the pitch on one side and the other behind the goal at the `` Bradford end '' . At
the opposite end , the `` Clayton end '' , the ground had been `` built up , thousands thus being provided for '' .
</item 11>

<item 12>
Manchester United F.C.
Non-League ( tiers 5 -- 11 ) 5 None 6 Curzon Ashton F.C. United of Manchester Salford City Stockport County 7 Altrincham Ashton United Stalybridge Celtic 8
Atherton Collieries Droylsden Hyde United Mossley Radcliffe Borough Ramsbottom United Trafford 9 Abbey Hey Ashton Athletic Irlam Maine Road West Didsbury &
Chorlton 10 Atherton Laburnum Rovers Chadderton Cheadle Town Daisy Hill Prestwich Heys Stockport Town 11 Ashton Town Eagley Wythenshawe Amateurs Competitions
Manchester Premier Cup Manchester Senior Cup Venues Boundary Park Bower Fold Broadhurst Park Butcher 's Arms Ground City of Manchester Stadium DW Stadium
Edgeley Park Ewen Fields Gigg Lane Macron Stadium Moss Lane Old Trafford Spotland Stadium Other topics Manchester derby Laureus World Sports Award for Team of
the Year winners 2000 : Manchester United F.C.
</item 12>

<item 13>
Manchester United F.C.
The team finished third in 2001 -- 02 , before regaining the title in 2002 -- 03 . They won the 2003 -- 04 FA Cup , beating Millwall 3 -- 0 in the final at the
Millennium Stadium in Cardiff to lift the trophy for a record 11th time . In the 2005 -- 06 season , Manchester United failed to qualify for the knockout phase
of the UEFA Champions League for the first time in over a decade , but recovered to secure a second - place league finish and victory over Wigan Athletic in the
2006 Football League Cup Final . The club regained the Premier League in the 2006 -- 07 and 2007 -- 08 seasons , and completed the European double by beating
Chelsea 6 -- 5 on penalties in the 2008 UEFA Champions League Final in Moscow 's Luzhniki Stadium . Ryan Giggs made a record 759th appearance for the club in
this game , overtaking previous record holder Bobby Charlton .
</item 13>

<item 14>
Manchester United F.C.
Wikimedia Commons has media related to Manchester United FC . Official website ( in Arabic ) ( in Chinese ) ( in English ) ( in French ) ( in Japanese ) ( in
Korean ) ( in Spanish ) Official statistics website Official Manchester United Supporters ' Trust Manchester United F.C.
</item 14>

<item 15>
Manchester United F.C.
wikipedia.org/w/index.php?title=Manchester_United_F.C.&oldid=838521139 '' Categories : Manchester United F.C. 1878 establishments in England Association
football clubs established in 1878 Association football clubs established in 1902 Companies established in 1878 Companies formerly listed on the London Stock
Exchange Companies listed on the New York Stock Exchange FA Cup winners Football clubs in England Football clubs in Trafford EFL Cup winners Former Football
League clubs G - 14 clubs Laureus World Sports Awards winners Premier League clubs Publicly traded sports companies Sport in Manchester UEFA Champions League
winning clubs UEFA Europa League winning clubs Hidden categories : Pages containing links to subscription - only content Wikipedia indefinitely move - protected
pages Wikipedia indefinitely semi-protected biographies of living people Use British English from August 2011 Use dmy dates from September 2017 Pages using
deprecated image syntax Football team templates which use short name parameter Articles containing potentially dated statements from 2017 All articles
containing potentially dated statements Articles with Arabic - language external links Articles with Chinese - language external links Articles with French -
language external links Articles with Japanese - language external links Articles with Korean - language external links Articles with Spanish - language
external links Wikipedia articles with VIAF identifiers
</item 15>

<item 16>
Manchester United F.C.
A key sponsorship relationship was with sportswear company Nike , who managed the club 's merchandising operation as part of a £ 303 million 13 - year
partnership between 2002 and 2015 . Through Manchester United Finance and the club 's membership scheme , One United , those with an affinity for the club can
purchase a range of branded goods and services . Additionally , Manchester United - branded media services -- such as the club 's dedicated television channel ,
MUTV -- have allowed the club to expand its fan base to those beyond the reach of its Old Trafford stadium .
</item 16>

<item 17>
Manchester United F.C.
Within four years , the stadium had cover on all four sides , as well as the ability to hold approximately 50,000 spectators , some of whom could watch from the
viewing gallery atop the Main Stand . However , following Manchester United 's first league title in 1908 and the FA Cup a year later , it was decided that Bank
Street was too restrictive for Davies ' ambition ; in February 1909 , six weeks before the club 's first FA Cup title , Old Trafford was named as the home of
Manchester United , following the purchase of land for around £ 60,000 . Architect Archibald Leitch was given a budget of £ 30,000 for construction ; original
plans called for seating capacity of 100,000 , though budget constraints forced a revision to 77,000 . The building was constructed by Messrs Brameld and Smith
of Manchester . The stadium 's record attendance was registered on 25 March 1939 , when an FA Cup semi-final between Wolverhampton Wanderers and Grimsby Town
drew 76,962 spectators .
</item 17>

<item 18>
Manchester United F.C.
Jump up ^ Ogden , Mark ( 7 April 2013 ) . `` Manchester United to sign £ 180m Aon deal to change name of Carrington training base '' . The Telegraph . Retrieved
28 January 2014 . Jump up ^ `` Admiral : Heritage '' . Admiral Sportswear . Archived from the original on 28 February 2009 . Retrieved 11 July 2010 . Jump up ^
Devlin ( 2005 ) , p. 149 . Jump up ^ Devlin ( 2005 ) , p. 148 . Jump up ^ Hamil ( 2008 ) , p. 127 . Jump up ^ `` Man Utd in £ 300m Nike deal '' . BBC News .
British Broadcasting Corporation . 3 November 2000 . Retrieved 24 June 2010 . Jump up ^ Wachman , Richard ( 24 April 2010 ) . `` Manchester United fans call on
corporate sponsors to back fight against Glazers '' . The Guardian . London : Guardian News and Media . Retrieved 14 July 2010 .
</item 18>

<item 19>
Manchester United F.C.
Nicknamed `` the Red Devils '' , the club was founded as Newton Heath LYR Football Club in 1878 , changed its name to Manchester United in 1902 and moved to its
current stadium , Old Trafford , in 1910 . Manchester United have won a record 20 League titles , 12 FA Cups , 5 League Cups and a record 21 FA Community
Shields . The club has also won three UEFA Champions Leagues , one UEFA Europa League , one UEFA Cup Winners ' Cup , one UEFA Super Cup , one Intercontinental
Cup and one FIFA Club World Cup . In 1998 -- 99 , the club became the first in the history of English football to achieve the treble of the Premier League , the
FA Cup and the UEFA Champions League . In 2016 -- 17 , by winning the UEFA Europa League , they became one of five clubs to have won all three main UEFA club
competitions . In addition , they became the only professional English club to have won every ongoing honour available to the first team that is organised by a
national or international governing body . The 1958 Munich air disaster claimed the lives of eight players .
</item 19>

<item 20>
Manchester United F.C.
on BBC Sport : Club news -- Recent results and fixtures Manchester United at Sky Sports Manchester United at Premier League Manchester United Football Club
Players Managers Reserves & Academy Records & statistics Current season History 1878 -- 1945 1945 -- 1969 1969 -- 1986 1986 -- 2013 Seasons Europe Munich air
disaster Munich air disaster Busby Babes United Home stadium North Road ( 1878 -- 1893 ) Bank Street ( 1893 -- 1910 ) Old Trafford ( 1910 -- present ) Stretford
End Sir Matt Busby Way Training ground The Cliff Trafford Training Centre Players 100 + appearances 25 -- 99 appearances 1 -- 24 appearances Sir Matt Busby
Player of the Year Rivalries League record by opponent Manchester derby Liverpool rivalry Leeds United rivalry Arsenal rivalry Supporters Independent Manchester
United Supporters Association Manchester United Supporters ' Trust Red Army Media MUTV MU Radio Inside United Red Issue Red News Related articles Fergie 's
Fledglings United Trinity F.C. United of Manchester Glazer ownership Mascots 1915 British football betting scandal Railway station The Class of ' 92 Book :
Manchester United F.C. Category : Manchester United F.C. Portal
</item 20>
=== END ITEM id=83628ed72232a5a6 ===
