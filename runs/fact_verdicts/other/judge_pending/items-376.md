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

=== ITEM id=6816d4238864c4ed ===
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
The second act of the evening was a dance number between Gandotra and Sharma . Gandotra entered the stage like a hero and Shetty later mentioned that it
reminded him of his first performance . He appreciated his growth a lot . Shetty told Sharma , that she does not give him any chance of finding any flaws in her
performances . The third act of the evening was a sizzling performance between Singh and Deo on the sensuous number ' ' Tumhe apna banana ka . ' ' The
performance melted into another iconic number by Raveena Tandon ' ' tip tip barsa paani ' ' and the duo danced in water . Both the judges appreciated the
performance a lot . Singh 's mother told that she came from a very orthodox background and she had to go through a lot of hardships in order to allow her
daughter to pursue her dreams . Shetty mentioned that Singh has become an inspiration for thousands of such girls in India who do not get an opportunity to rise
and shine . Her mom came on stage to take the first autograph of her daughter .
</item 1>

<item 2>
India's Next Superstars
Quizzing in India Sell Me the Answer Thatt Antha Heli Singing Airtel Super Singer Airtel Super Singer Junior Fame Gurukul Idea Star Singer Indian Idol Sa Re Ga
Ma Pa ( Sa Re Ga Ma Pa L'il Champs ) Voice of India Lip Sing Battle Sports Box Cricket League BCL Punjab Zee 20 Cricket League Others Bigg Boss Bigg Boss Bangla
Bigg Boss Tamil Bigg Boss Kannada Bigg Boss Telugu Biggest Loser Jeetega India 's Got Talent Lead India Malayalee House National Bingo Night Sacch Ka Saamna
Defunct Ad Mad Show Antakshari -- The Great Challenge Baazi Kiski Biggest Loser Jeetega Boogie Woogie Champions of the World Dance Premier League Deal Ya No
Deal Fame X Idea Star Singer India 's Magic Star Iss Jungle Se Mujhe Bachao Jo Jeeta Wohi Super Star Junoon Lead India Mastermind India Perfect Bride National
Bingo Night Sawaal Dus Crore Ka Swayamwar Titan Antakshari Zee Cinestars Zor Ka Jhatka Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
India's Next Superstars
Nushrat Bharucha & Sunny Singh Episode 13 & 14 - Sonakshi Sinha Episode 18 - Urvashi Rautela Episode 19 - Shreyas Talpade Episode 22 - Tiger Shroff Finale -
Badshah According to various outlets , Rani Mukherjee who was supposed to make an appearance on the show , to promote her latest film `` Hichki '' , was forced
to cancel shooting of the 7th and 8th episode , after shooting some portions . She could not continue due to excruciating back pain and a high fever . Thus ,
there was no guest appearance in Episode 7 and 8 . Scoring chart ( edit ) Place Actor / Actress Episodes Finals Total score ( 175 ) 3 - 4 5 - 6 7 - 8 9 - 10 11
- 12 13 - 14 15 - 16 17 - 18 19 - 20 21 - 22 23 - 24 25 - 26 Aman Gandotra 8 12 14 14 7 + 3 = 10 9 + 3 = 12
</item 3>

<item 4>
India's Next Superstars
The sheer brilliance of their performance brought tears to everyone 's eyes . Bagri played the role of the joker and Prajapati his daughter . This heart -
wrenching performance based on a joker 's life left everyone teary - eyed . Johar appreciated Bagri 's performance and praised Prajapati 's growth on the show.
Bagri scored eight and Prajapati scored the same . The next performance was based on the friendship between Maharana Pratap and Bhamashah played by Taluja and
Nanda . The judges felt that they failed to create the awe which such historical acts should create . Taluja scored six which created his exit later and Nanda
scored eight . The judges also came up with a fun Bollywood game for the contestants Nanda and Gandotra . They asked them a few questions about Bollywood films
and advised them to improve their knowledge about the movies by watching the iconic ones . The boys were given the challenge of dancing on Salman Khan 's super
hit songs in the dance relay round .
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
Retrieved 2018 - 04 - 08 . External links ( edit ) India 's Next Superstars Streaming on Hotstar Current broadcasts on Star Plus Currently broadcast Primetime
soap opera Har Shaakh Pe Ullu Baithaa Hai Ikyawann Ishqbaaaz Kullfi Kumarr Bajewala Naamkarann Tu Sooraj , Main Saanjh Piyaji Yeh Hai Mohabbatein Yeh Rishta Kya
Kehlata Hai Weekend Khichdi Reality television shows in India Adventure Fear Factor India ( Fear Factor : Khatron Ke Khiladi ) Survivor India Roadies Comedy
Comedy Circus Comedy Nights Bachao Comedy Nights Live Comedy Nights with Kapil Majaa Talkies Comedy Superstars Laugh India Laugh Lunars Comedy Express Mirakkel
The Great Indian Laughter Challenge The Kapil Sharma Show Dance D 4 Dance Dance Bangla Dance Dance India Dance Dance Plus Dance Champions Jhalak Dikhhla Jaa
Jodi Number One Just Dance Nach Baliye Dating MTV Splitsvilla Power Couple Food Dhe Chef Foodistan MasterChef India Kitchen Champion Game 10 Ka Dum Deal Ya No
Deal India Poochega Sabse Shaana Kaun ?
</item 6>

<item 7>
India's Next Superstars
The episode started with some blockbuster songs of Sridevi . Her recent death had caused a huge vacuum in the industry . There were four wild card entries today
- Harshvardhan Deo , Elisha Mayor , Tapan Singh , Simran Choudhary . Top ten finalists for this show performed in this episode and episode 16 . Gandotra and
Sharma presented another comedy act based on ghosts . The audience loved the performance and Shetty stated that Gandotra 's comic timing is great . Gandotra
mentioned that he was not aware of his talents as a good comedian . Shetty had given the tag of Lady Govinda and today she has again proven him right . They
danced to the tunes of the popular song ' ' Party with the Bhootnath ' ' and it was extremely hilarious . He scored perfect ten and Sharma scored the same for
this act . Sharma had gone to her hometown Lucknow , and she received a grand welcome from the residents there . She had got sweets for everyone on the set .
The hosts asked the contestants about their experience when the wild card entries came in the pathshala .
</item 7>

<item 8>
India's Next Superstars
The judges stated that they liked the performance of the girls more than that of the boys . Bagri who was the winner of the spotlight challenge depicted the
life of ace cricketer Yuvraj Singh very successfully on stage . The roars and clapping from the audience clearly showed how much they appreciated this act . The
tragic portion of the act when Singh was battling with cancer brought tears to the eyes of many . Shetty was very impressed with the performance , and mentioned
that it 's good that he did n't try to copy Singh , it would have looked comic . Bagri talked about the battle his father had to fight when he was detected with
cancer . The final score for this act was a perfect ten . Kapur and Ahlawat presented a sweet act based on Karva Chauth . The judges liked the way Ahlawat
picked up the Hariyanvi dialect and gave him a score of six . They pointed out the areas of improvement for him . This was the lowest score for the evening
which later created Ahlawat 's exit . Kapur scored six for the act too .
</item 8>

<item 9>
India's Next Superstars
ELIMINATED ON 18 MARCH 2018 Heli Vyas ELIMINATED ON 4 FEBRUARY 2018 Kanikka Kapur ELIMINATED ON 25 FEBRUARY 2018 Laveena Keswani ELIMINATED ON 21 JANUARY 2018
Lekha Prajapati SEMIFINALIST ; ELIMINATED ON 1 APRIL 2018 Naina Singh RUNNER UP Natasha Bharadwaj WINNER Pranati Rai Prakash ELIMINATED ON 18 FEBRUARY 2018
Sahiba Bhasin ELIMINATED ON 28 JANUARY 2018 Simran Choudhary WILD - CARD ENTRY ON 3 MARCH 2018 ; ELIMINATED ON 11 MARCH 2018 Shruti Sharma 2nd Winner Guest
appearance ( edit ) Episode 1 & 2 - Priyanka Chopra Episode 3 & 4 - Sidharth Malhotra Episode 5 & 6 - Kangana Ranaut Episode 9 & 10 - Kartik Aaryan ,
</item 9>

<item 10>
India's Next Superstars
India 's next Superstars - Wikipedia India 's next Superstars Jump to : navigation , search This article may require copy editing for MOS issues (
Capitalization , bold , etc . ) . You can assist by editing it . ( April 2018 ) ( Learn how and when to remove this template message ) India 's Next Superstars
Genre Reality Based on Acting Presented by Rithvik Dhanjani Karan Wahi Judges INS Judges : Rohit Shetty Karan Johar INS Pathshala Judges : Mukesh Chhabra Mahesh
Bhatt Country of origin India No. of seasons No.
</item 10>

<item 11>
India's Next Superstars
The next performance was by Natasha Bharadwaj and Shariq Nanda and they explored the life after the marriage for Suri ji and Tani ji in the Sharukh Khan
Blockbuster movie Rab Ne Bana Di Jodi . The melodramatic performance of the act was appreciated by Shetty and Johar . The honesty and sincerity of both the
actors was evident and Johar wished Nanda luck that one day his name will appear in the initial credits of a blockbuster film . Natasha 's mother who was
present in the audience broke down with pride after watching her daughter perform . Chopra complimented them stating that this act was her favorite performance
of the evening . The third performance of the evening was of Karan Taluja and Jash Bahl and they based their act on the patriotic film Border . The emotional
performance of Bahl when he died at the end of the act , was immensely appreciated by Johar . The judges mentioned that they would clap for Bahl when he
receives his first filmfare award . Chopra loved the fact that the audience gave this act a standing ovation .
</item 11>

<item 12>
India's Next Superstars
14 14 7 + 3 = 10 9 + 3 = 12 10 + 3 = 13 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 4 = 14 Winner 141 Natasha Bharadwaj 9 18 14 15 10 + 5 = 15 10 + 5 = 15 10 + 5 =
15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Winner 166 2 / 3 Finalists Aashish Mehrotra 8 16 18 20 8 + 4 = 12 10 + 4 = 14 8 + 4 = 12 10 + 4 = 14 10 + 5 =
15 8 + 5 = 13 10 + 4 = 14 Runner up 156 Shruti Sharma 9 18 19 18 10 + 5 = 15 10 + 4 = 14 10 + 4 =
</item 12>

<item 13>
India's Next Superstars
Mehrotra talked about his personal experience of casting couch in the industry and Shetty condemned it . The judges gave acting tips to the actors . Singham
Returns inspired the plot for the fourth performance and Ahmad Masih Vali and Lekha Prajapati played the roles of a cop and his demanding wife . This comedy act
was loved by Shetty . Vali was completely smitten by the presence of Chopra . She advised the actors to take the academy seriously and make the most of it .
Naina Singh from Moradabad made a great entry along with Shruti Sharma to present the sequel of Bhansali 's blockbuster movie Devdas which had done a business
of close to 1000 million rupees . The comic punches made even the judges smile . The fifth act for the evening was quite a success due to the sizzling
performance of both the talented actresses . Aman Gandotra played the role Rehan ( Played by Aamir Khan ) and Angela Krislinzki played the role of Zooni (
Played by Kajol ) in the remake of the 1.05 billion rupees grossing movie Fanaa .
</item 13>

<item 14>
India's Next Superstars
Contents ( hide ) 1 Concept 2 Contestants 3 Guest appearance 4 Scoring chart 5 Synopsis of Episodes 6 Lights Camera Superstar cocktails 7 Superstars Ki
Paathshaala 8 References 9 External links Concept ( edit ) The new talent hunt show of Karan Johar and Rohit Shetty is concerned , ten males and ten females
will be living under one roof , and every day they will be assigned for tasks and will be judged on the basis of their performances . Additionally , two more
males and females , will join the competition as Wild - Cards . The two winners will be rewarded with a three - film deal with Dharma Productions house .
Contestants ( edit ) BOYS Names Notes Aashish Mehrotra RUNNER UP Ahmed Masih ELIMINATED ON 25 FEBRUARY 2018 Aman Gandotra WINNER Ansh Bagri SEMIFINALIST ;
</item 14>

<item 15>
India's Next Superstars
Entry of Johar too was magical when he states in a filmy style that ' ' Supertars are not born , they are created by the KJo Magic ' ' and he dances to the
tunes of ' ' Dil Chori Saada Ho Gaya . ' ' Shetty enters with a bang on a prototype of a car and shouts ' ' Lights , camera , action ' ' and both of them state
that history will be created with this show . They also state that from Monday , the 20 contestants will enter the ' ' Superstars Academy ' ' where they will
receive training in voice modulation , acting , choreography , dancing and various other aspects of a film which will make them a complete superstar . They will
also have to face challenges every day , and between Mondays to Fridays , they will be in the academy preparing themselves for the gala performances to be
presented on Saturdays and Sundays . Wahi and Dhanjani added to the fun quotient of the show and introduced themselves as BKBs ( Bollywood ke Bhawre - Bees of
Bollywood ) . The theme of this episode is ' ' Picture Abhi Baaki Hai ' ' ( The movie is still remaining ) .
</item 15>

<item 16>
India's Next Superstars
Gandotra was impressed with the wigs and the earrings which were given to them along with the costumes to make their acts look perfect . References ( edit )
Jump up ^ `` Karan Johar , Rohit Shetty to judge a new talent show '' . DNA . Chaya Unnikrishnan . Retrieved November 3 , 2017 . Jump up ^ `` Masaba Gupta
designs Karan Johar 's outfits for India 's Next Superstars '' . Firstpost . IANS . Retrieved November 16 , 2017 . Jump up ^ `` Exclusive Aman Gandotra ,
Natasha Bharadwaj and Shruti Sharma were declared winners of India 's Next Superstars '' . The Indian Express . 2018 - 04 - 07 . Retrieved 2018 - 04 - 08 .
</item 16>

<item 17>
India's Next Superstars
The fourth act of the evening had the strong message of inter-caste marriages , and how they are perceived in India . Delhi 's baby doll Kapur played the role
of a Muslim girl , and Vali that of a Hindu boy . Both of them were in love ; however , their families did not approve of it . The soulful performance moved the
audience and judges alike and Johar stated that it 's difficult to give comments immediately after such intense acts . Vali scored fourteen and Kapur scored a
high nineteen . The hosts played a weird game of ' ' yes / no ' ' with the judges and special guest Ranaut and Johar confessed that he has stolen toiletries
from hotel rooms . He also confessed that once he had stolen a pillow too . Ranaut was asked about her plans of marriage to which she stated that everyone will
get to know about it , as everything about her personal life comes up on the newspapers . Ranaut left the contestants with some motivating words , and stated
that she would like to meet them again soon . Choudhary and Bhasin were eliminated from the academy .
</item 17>

<item 18>
India's Next Superstars
The comic timing of Mehrotra was appreciated by both the judges , and Johar said that this is his finest performance so far . Mehrotra scored a perfect twenty .
Sharma was just supporting Mehrotra in this act . Mehrotra talked about a tragic incident of his life when his father was jailed . He talked about the fact that
his father has taught him loyalty , and he is very inspired by him . He also talked about the fact that he took five years to prepare himself before he presents
himself in front of Shetty and Johar . Shetty appreciated his passion and hard work , and promised that if he ever comes to his office , he will stand up for
him . The hosts played a game with the contestants and the judges . They had translated the famous dialogues in English , and had urged the contestants to
decipher the dialogues . The audience enjoyed all the small acts of the hosts which they presented in between the acts . The judges initially declared there
will be four eliminations tonight . Gandotra , Bharadwaj , Nanda , Ahlawat , Prakash and were initially called on the stage .
</item 18>

<item 19>
India's Next Superstars
Episode 25 This episode was aired on 07 Apr 2018 ( Saturday ) . The format of this episode was changed a bit . The contestants were scored on a forty pointer
scale ( ten marks for acting and ten marks for dancing by each judge ) and the scores were put in a secret ballot to be revealed at the end of the show . Shetty
declared that along with the movie contract with Dharma Productions , the contestants will win a cash prize of ten lakh rupees each and a gift hamper from close
up . Also the contestants will have to perform today along with an established actor in the industry . The trophy for the contest was presented to the audience
and Johar talked about the importance of the first award . He talked about the special bond he shares with his first filmfare award . There were audio visual
clippings shown in the background where the contestants talked about their first day in the academy , and how they are feeling now while leaving it . They
talked about the rehearsals , the friendship they shared , the fights they had and all other nostalgic moments .
</item 19>

<item 20>
India's Next Superstars
of seasons No. of episodes INS : 25 ( as of 7 April 2018 ) INS Pathshala : 60 ( as of 6 April 2018 ) Production Running time 1 hr 30 mins Production company ( s
) Dharma Productions Endemol Shine India Distributor Star India Release Original network STAR Plus Picture format 720p SDTV 1080p HDTV Original release 13
January ( 2018 - 01 - 13 ) -- 8 April 2018 External links Hotstar India 's Next Superstars is a talent - searcher Indian reality show , which premiered on Star
Plus and is streamed on Hotstar . Karan Johar and Rohit Shetty are the judges for the show . Aman Gandotra and Natasha Bharadwaj are declared winners of 2018
season , alongside Shruti Sharma who won a ' Special Mention ' award . Runners up in the male category were Aashish Mehrotra and Harshvardhan Deo and in the
female category were Naina Singh and Shruti Sharma .
</item 20>
=== END ITEM id=6816d4238864c4ed ===

=== ITEM id=e951051690a02daa ===
Gold sentences and facts:
Sentence 0: Cuban War of Independence An estimated 200,000 Cubans died in Spanish concentration camps . Date February 24 , 1895 -- February 15 , 1898 ( 2 years , 11 months , 3 weeks and 1 day ) Location Cuba ( Caribbean ) Result Cuban victory American Intervention ; Expulsion of the Spanish colonial government during Spanish -- American War ( 1898 ) . Treaty of Paris United States Military Government in Cuba Cuban independence Belligerents Spain Spanish Cuba Spanish Philippines Cuban nationalists United States Commanders and leaders Arsenio Linares Manuel Macías Ramón Blanco Valeriano Weyler Patricio Montojo Pascual Cervera Máximo Gómez Calixto García José Martí † Antonio Maceo † Nelson A. Miles William Shafter George Dewey William T. Sampson Strength 196,000 53,774 rebels 28,000 -- 60,000 US regulars and 200,000 + volunteers Casualties and losses 786 killed in action 8,627 DOW 53,313 dead from disease 900 killed in action ( 1898 ) 5,180 Cuban insurgents died in combat 3,437 Cuban insurgents dead from disease 385 US soldiers died in combat 2,061 US soldiers dead from disease 300,000 total Cubans dead ( most of them civilian fatalities in the concentration camps )
  Fact 0.0: An estimated 200,000 Cubans died in Spanish concentration camps.
  Fact 0.1: The Cuban War of Independence started on February 24, 1895.
  Fact 0.2: The Cuban War of Independence ended on February 15, 1898.
  Fact 0.3: The Cuban War of Independence lasted 2 years, 11 months, 3 weeks and 1 day.
  Fact 0.4: The Cuban War of Independence took place in Cuba in the Caribbean.
  Fact 0.5: The result of the Cuban War of Independence was a Cuban victory.
  Fact 0.6: The result of the Cuban War of Independence included American intervention.
  Fact 0.7: The result of the Cuban War of Independence included the expulsion of the Spanish colonial government.
  Fact 0.8: The expulsion of the Spanish colonial government happened during the Spanish-American War (1898).
  Fact 0.9: The Treaty of Paris is listed as a result.
  Fact 0.10: The United States Military Government in Cuba is listed as a result.
  Fact 0.11: Cuban independence is listed as a result.
  Fact 0.12: The belligerents were Spain, Spanish Cuba, Spanish Philippines, Cuban nationalists and the United States.
  Fact 0.13: The commanders and leaders listed include Arsenio Linares, Manuel Macias, Ramon Blanco, Valeriano Weyler, Patricio Montojo and Pascual Cervera.
  Fact 0.14: The commanders and leaders listed include Maximo Gomez, Calixto Garcia, Jose Marti (died) and Antonio Maceo (died).
  Fact 0.15: The commanders and leaders listed include Nelson A. Miles, William Shafter, George Dewey and William T. Sampson.
  Fact 0.16: The strength figures include 196,000 and 53,774 rebels.
  Fact 0.17: The strength figures include 28,000 to 60,000 US regulars.
  Fact 0.18: The strength figures include 200,000 or more volunteers.
  Fact 0.19: 786 were killed in action.
  Fact 0.20: 8,627 died of wounds.
  Fact 0.21: 53,313 died from disease.
  Fact 0.22: 900 were killed in action in 1898.
  Fact 0.23: 5,180 Cuban insurgents died in combat.
  Fact 0.24: 3,437 Cuban insurgents died from disease.
  Fact 0.25: 385 US soldiers died in combat.
  Fact 0.26: 2,061 US soldiers died from disease.
  Fact 0.27: The total of Cubans dead was 300,000.
  Fact 0.28: Most of the 300,000 Cubans dead were civilian fatalities in the concentration camps.
Sentence 1: Martí was killed shortly after landing on May 19 , 1895 , at Dos Rios , but Máximo Gomez and Antonio Maceo fought on , taking the war to all parts of Oriente . By the end of June , all of Camagüey was at war . Based on new research in Cuban sources , historian John Lawrence Tone demonstrated that Gomez and Maceo were the first to force the civilian forces to choose sides . `` Either they relocated to the east side of the islands , where the Cubans controlled the mountainous terrain , or they would be accused of supporting the Spanish and be subject to immediate trial and execution . '' Continuing west , they were joined by 1868 war veterans , such as Polish internationalist General Carlos Roloff and Serafín Sánchez in Las Villas , who brought weapons , men and experience to the revolutionaries ' arsenal .
  Fact 1.0: Jose Marti was killed shortly after landing on May 19, 1895.
  Fact 1.1: Jose Marti was killed at Dos Rios.
  Fact 1.2: Maximo Gomez fought on after Marti was killed.
  Fact 1.3: Antonio Maceo fought on after Marti was killed.
  Fact 1.4: Gomez and Maceo took the war to all parts of Oriente.
  Fact 1.5: By the end of June, all of Camaguey was at war.
  Fact 1.6: Historian John Lawrence Tone demonstrated, based on new research in Cuban sources, that Gomez and Maceo were the first to force the civilian forces to choose sides.
  Fact 1.7: Civilians had to relocate to the east side of the islands, where the Cubans controlled the mountainous terrain, or be accused of supporting the Spanish.
  Fact 1.8: Civilians who were accused of supporting the Spanish would be subject to immediate trial and execution.
  Fact 1.9: Gomez and Maceo continued west.
  Fact 1.10: Gomez and Maceo were joined by 1868 war veterans.
  Fact 1.11: Polish internationalist General Carlos Roloff was one of the 1868 war veterans who joined them.
  Fact 1.12: Serafin Sanchez was one of the 1868 war veterans who joined them in Las Villas.
  Fact 1.13: The 1868 war veterans brought weapons, men and experience to the revolutionaries' arsenal.
Sentence 2: During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class . The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class . The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in 1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida . His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians in both the U.S. and Cuba .
  Fact 2.0: During the years 1869 to 1888, the so-called Rewarding Truce took place.
  Fact 2.1: The Rewarding Truce lasted 17 years.
  Fact 2.2: The Rewarding Truce lasted from the end of the Ten Years' War in 1878.
  Fact 2.3: There were fundamental social changes in Cuban society during the Rewarding Truce.
  Fact 2.4: Slavery was abolished in October 1886.
  Fact 2.5: Freedmen joined the ranks of farmers and the urban working class after the abolition of slavery.
  Fact 2.6: The Cuban economy could no longer sustain itself with the shift and changes.
  Fact 2.7: Many wealthy Cubans lost their property.
  Fact 2.8: Many wealthy Cubans joined the urban middle class.
  Fact 2.9: The number of sugar mills dropped and efficiency increased.
  Fact 2.10: Only companies and the most powerful plantation owners remained in business.
  Fact 2.11: The Central Board of Artisans was formed in 1879.
  Fact 2.12: Many more such groups followed across the island.
  Fact 2.13: Jose Marti was deported to Spain a second time in 1878.
  Fact 2.14: Jose Marti moved to the United States in 1881.
  Fact 2.15: In the United States, Marti mobilized support from the Cuban exile community.
  Fact 2.16: Marti mobilized support especially in Ybor City (Tampa area) and Key West, Florida.
  Fact 2.17: Marti's goal was revolution to achieve independence from Spain.
  Fact 2.18: Marti lobbied against the U.S. annexation of Cuba.
  Fact 2.19: Some politicians in both the U.S. and Cuba desired the U.S. annexation of Cuba.

Retrieved items:
<item 1>
Cuban War of Independence
As the war went on , the major obstacle to Cuban success was weapons supply . Although weapons and funding came from within the Cuban exile community and
supporters in the United States , the supply operation violated American laws . These were enforced by the U.S. Coast Guard : of 71 attempted re-supply missions
, only 27 got through ; 5 were stopped by the Spanish , but 33 were stopped by the U.S. Coast Guard . In 1897 , the liberation army maintained a privileged
position in Camagüey and Oriente , where the Spanish controlled only a few cities . Spanish Liberal leader Práxedes Mateo Sagasta admitted in May 1897 : ``
After having sent 200,000 men and shed so much blood , we do n't own more land on the island than what our soldiers are stepping on '' . The rebel force of
3,000 defeated the Spanish in various encounters , such as the Battle of La Reforma , and forcing the surrender of Las Tunas on August 30 . The Spaniards were
kept on the defensive . Las Tunas had been guarded by over 1,000 well - armed and well - supplied men .
</item 1>

<item 2>
Cuban War of Independence
In mid-September , representatives of the five Liberation Army Corps assembled in Jimaguayú , Camagüey to approve the `` Jimaguayú Constitution . '' They
established a central government , which grouped the executive and legislative powers into one entity named `` Government Council '' , headed by Salvador
Cisneros and Bartolomé Masó . After some time of consolidation in the three eastern provinces , the liberation armies headed for Camagüey and then Matanzas ,
outmaneuvering and deceiving the Spanish Army several times . They defeated Spanish Gen. Arsenio Martínez - Campos y Antón , who had gained victory in the Ten -
Year War , and killed his most trusted general at Peralejo . Campos tried the same strategy he had employed in the Ten Years ' War , constructing a broad belt
across the island , called the trocha , about 80 km long and 200 m wide . This defense line was to confine rebel activities to the eastern provinces . The belt
was developed along a railroad from Jucaro in the south to Morón in the north .
</item 2>

<item 3>
Cuban War of Independence
The insurrection began on February 24 , 1895 , with uprisings all across the island . In Oriente , the most important ones took place in Santiago , Guantánamo ,
Jiguaní , San Luis , El Cobre , El Caney , Alto Songo , Bayate , and Baire . The uprisings in the central part of the island , such as Ibarra , Jagüey Grande ,
and Aguada , suffered from poor coordination and failed ; the leaders were captured , some of them deported and some executed . In the province of Havana , the
insurrection was discovered before it was underway , and authorities detained its leaders . The insurgents further west in Pinar del Río were ordered by rebel
leaders to wait . On April 1 and 11 , 1895 , the main Mambi leaders landed on two expeditions in Oriente : Major General Antonio Maceo along with 22 members
near Baracoa , and José Martí , Máximo Gómez and 4 other members in Playitas .
</item 3>

<item 4>
After slavery ended in 1886, Cuba’s society and economy changed, while José Martí organized exiles and founded the Cuban Revolutionary Party to win independence
without U.S. annexation. Rebellion began in 1895; the 1897 constitution placed military command under civilian rule. The USS Maine exploded in Havana in 1898,
intensifying U.S. public pressure for intervention. Congress backed Cuban independence, disclaimed annexation through the Teller Amendment, and declared war on
Spain in April
</item 4>

<item 5>
Cuban War of Independence
When Cuba 's first war of independence broke out in 1868 , some of those same soldiers were assigned to Cuba ; they brought along what by then become a
derogatory Spanish slur for insurgents . The Cubans adopted the name with pride . After the Ten Years ' War , the government had forbidden possession of weapons
by private individuals . From the beginning of the uprising , the rebels were hampered by the lack of suitable weapons . They compensated by using guerrilla -
style fighting , based on quick raids and fades to the environment , the element of surprise , mounting their forces on fast horses , and using machetes against
regular troops on the march . They acquired most of their weapons and ammunition in raids on the Spaniards . Between June 11 , 1895 , and November 30 , 1897 ,
out of sixty attempts to bring weapons and supplies to the rebels from outside the country , only one succeeded through the protection of the British . Twenty -
eight ships were intercepted within U.S. territory ; five were intercepted at sea by the U.S.
</item 5>

<item 6>
Cuban War of Independence
Around that time , Spanish forces in Cuba numbered about 80,000 , of which 20,000 were regular troops and 60,000 were Spanish and Cuban volunteer militia . The
latter were a locally enlisted force that took care of most of the `` guard and police '' duties on the island . Wealthy landowners would `` volunteer '' a
number of their slaves to serve in this force , which was under local control as militia and not under official military command . By December , Spain had sent
98,412 regular troops to the island , and the colonial government increased the Volunteer Corps to 63,000 men . By the end of 1897 , there were 240,000 regulars
and 60,000 irregulars on the island . The revolutionaries were far outnumbered . The Mambises were named after the Negro Spanish officer , Juan Ethninius Mamby
who joined the Dominican fight for independence in 1844 . The Spanish soldiers referred to the insurgents in the Dominican Republic as `` the men of Mamby '' or
`` Mambies '' .
</item 6>

<item 7>
In mid-September, representatives of Cuba’s five Liberation Army Corps adopted the Jimaguayú Constitution, creating a Government Council led by Salvador
Cisneros and Bartolomé Masó. Rebel forces outmaneuvered Spanish troops and crossed Martínez-Campos’s fortified Júcaro–Morón trocha, designed to contain them in
eastern Cuba. They invaded all provinces, reaching the island’s western tip on January 22, 1896. Replaced by Val
</item 7>

<item 8>
Cuban War of Independence
Such coverage continued after Spain had replaced Weyler and changed its policies . American public opinion was very much in favor of intervening on behalf of
the Cubans . In January 1898 , a riot by Cuban Spanish loyalists against the new autonomous government broke out in Havana . They destroyed the printing presses
of four local newspapers that had published articles critical of Spanish Army atrocities . The U.S. Consul - General cabled Washington with fears for the lives
of Americans living in Havana . In response , the battleship USS Maine was sent to Havana in the last week of January . On February 15 , 1898 , the Maine was
rocked by an explosion , killing 258 of the crew and sinking the ship in the harbor . At the time , a military Board of Investigations decided that the Maine
had exploded due to the detonation of a mine underneath the hull . However , later investigations decided that it was likely something inside the ship , though
the cause of the explosion has not been clearly established to this day .
</item 8>

<item 9>
The 1895 uprising succeeded mainly in Oriente; poorly coordinated central revolts failed, Havana leaders were arrested, and western rebels initially waited.
Maceo, Martí, and Gómez landed in April. Martí was killed in May, but Gómez and Maceo spread the war westward, joined by veterans and new forces. Spanish
reconcentration orders displaced civilians; an estimated 155,000–170,000 died. Maceo was killed in December
</item 9>

<item 10>
Spanish forces in Cuba grew from about 80,000 to 300,000 regular and irregular troops by late 1897, vastly outnumbering the rebels. Insurgents, called Mambises
after a Dominican independence fighter, faced severe weapons shortages and used guerrilla raids, fast horses, and machetes. U.S. enforcement intercepted most
foreign resupply attempts. Despite this, rebels held much of Camagüey and Oriente, defeated Spanish forces, and captured Las Tunas in August
</item 10>

<item 11>
Cuban War of Independence
Blaine 's vision did not allow the existence of an independent Cuba . `` Martí noticed with alarm the movement to annex Hawaii , viewing it as establishing a
pattern for Cuba ... '' War This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( February 2012 ) ( Learn how and when to remove this template message ) On December 25 , 1894 , three ships ; the
Lagonda , the Almadis and the Baracoa , set sail for Cuba from Fernandina Beach , Florida , loaded with soldiers and weapons . Two of the ships were seized by
US authorities in early January , but the proceedings went ahead . Not to be dissuaded , on March 25 , Martí presented the Manifesto of Montecristi , which
outlined the policy for Cuba 's war of independence : The war was to be waged by blacks and whites alike ; Participation of all blacks was crucial for victory ;
Spaniards who did not object to the war effort should be spared , Private rural properties should not be damaged ; and The revolution should bring new economic
life to Cuba .
</item 11>

<item 12>
Cuban War of Independence
Contents ( hide ) 1 Background 2 War 3 The Maine incident 4 The Spanish -- American War 5 Peace 6 Analysis 7 See also 8 References 9 Further reading Background
During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were
fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class .
The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class
. The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the
Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in
1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida .
</item 12>

<item 13>
Cuban War of Independence
As stipulated at the Jimaguayü Assembly two years earlier , a second Constituent Assembly met in La Yaya , Camagüey , on October 10 , 1897 . The newly adopted
constitution provided that military command was to be subordinated to civilian rule . The government was confirmed , naming Bartolomé Masó President and Domingo
Méndez Capote Vice President . Madrid decided to change its policy towards Cuba , and replaced Weyler . It also drew up a colonial constitution for Cuba and
Puerto Rico , and installed a new government in Havana . But with half the country out of its control and the other half in arms , the colonial government was
powerless and these changes were rejected by the rebels . The Maine incident Main article : USS Maine ( ACR - 1 ) Wreckage of the Maine , 1898 The Cuban
struggle for independence had captured the American imagination for years . Some newspapers had agitated for US intervention , especially because of its large
financial investment , and featured sensational stories of Spanish atrocities against the native Cuban population , which were exaggerated for propaganda . Such
coverage continued after Spain had replaced Weyler and changed its policies .
</item 13>

<item 14>
Cuban War of Independence
On December 10 , 1898 , the United States and Spain signed the Treaty of Paris , which recognized Cuban independence . Although the Cubans had participated in
the liberation efforts , the United States prevented Cuba from participating in the Paris peace talks and signing the treaty . The treaty set no time limit for
U.S. occupation and the Isle of Pines was excluded from Cuba . The treaty officially granted Cuba 's independence , but U.S. General William R. Shafter refused
to allow Cuban General Calixto García and his rebel forces to participate in the surrender ceremonies in Santiago de Cuba . Analysis Most Spanish historians
argue that the insurgency could not have succeeded on its own . Cuban historians argue the Cubans were on the verge of winning in 1898 and needed no outside
help . See also José Semidei Rodríguez Juan Ríus Rivera References Jump up ^ `` Liberty , Equality , Power : A History of the American People , Volume II :
Since 1863 , Concise Edition '' ^ Jump up to : Clodfelter ( 2017 ) .
</item 14>

<item 15>
Cuban War of Independence
Cuban war of independence - wikipedia Cuban war of independence Jump to : navigation , search The neutrality of this article is disputed . Relevant discussion
may be found on the talk page . Please do not remove this message until conditions to do so are met . ( March 2014 ) ( Learn how and when to remove this
template message ) Cuban War of Independence An estimated 200,000 Cubans died in Spanish concentration camps . Date February 24 , 1895 -- February 15 , 1898 ( 2
years , 11 months , 3 weeks and 1 day ) Location Cuba ( Caribbean ) Result Cuban victory American Intervention ; Expulsion of the Spanish colonial government
during Spanish -- American War ( 1898 ) . Treaty of Paris United States Military Government in Cuba Cuban independence Belligerents Spain Spanish Cuba Spanish
Philippines Cuban nationalists United States Commanders and leaders Arsenio Linares Manuel Macías Ramón Blanco Valeriano Weyler Patricio Montojo Pascual Cervera
Máximo Gómez Calixto García José Martí † Antonio Maceo † Nelson A. Miles William Shafter George Dewey William T.
</item 15>

<item 16>
The Cuban War of Independence (February 1895–February 1898) was Cuba’s third and final liberation war against Spain, following the Ten Years’ War and Little
War. Cuban nationalists fought Spanish forces; the conflict’s final months became part of the Spanish–American War, drawing U.S. forces into Cuba and other
Spanish territories. Spain’s colonial government was expelled, leading to Cuban independence and U.S. military rule before the 1902 republic. An estimated
200,000–
</item 16>

<item 17>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 17>

<item 18>
Cuba’s 1895–98 independence war, led by José Martí, Gómez, and Maceo, spread from Oriente across the island despite Spanish troop superiority and rebel arms
shortages. Spain’s reconcentration policy caused an estimated 155,000–170,000 civilian deaths. The 1898 USS Maine explosion helped spur U.S. intervention; the
United States defeated Spain, and the Treaty of Paris recognized Cuban independence but excluded Cubans from negotiations. U.S. occupation
</item 18>

<item 19>
Cuban War of Independence
Republic of Cuba ( 1902 -- 1959 ) Cuban Pacification ( 1906 -- 1909 ) Negro Rebellion ( 1912 ) Sugar Intervention ( 1917 -- 1922 ) Cuban Revolution ( 1953 --
1959 ) Republic of Cuba ( 1959 -- ) Bay of Pigs Invasion Cuban Missile Crisis Intervention in Angola Special Period Cuban Thaw Timeline Topical Military history
Cuba portal The Cuban War of Independence ( Spanish : Guerra de Independencia cubana , 1895 -- 98 ) was the last of three liberation wars that Cuba fought
against Spain , the other two being the Ten Years ' War ( 1868 -- 1878 ) and the Little War ( 1879 -- 1880 ) . The final three months of the conflict escalated
to become the Spanish -- American War , with United States forces being deployed in Cuba , Puerto Rico , and the Philippine Islands against Spain . Historians
disagree as to the extent that United States officials were motivated to intervene for humanitarian reasons but agree that yellow journalism exaggerated
atrocities attributed to Spanish forces against Cuban civilians .
</item 19>

<item 20>
Cuban War of Independence
Weyler 's methods reached their height on October 21 , 1896 , when he ordered all countryside residents and their livestock to gather within eight days in
various fortified areas and towns occupied by his troops . Death of Maceo in 1896 Hundreds of thousands of people had to leave their homes and were subjected to
appalling and inhumane conditions in the crowded towns and cities . Together with the forced reconcentrations done by the rebels in the eastern provinces , it
is estimated that 25 to 30 percent of the civilian population subjected to it died during the three years of warfare . Using a variety of sources , Tone
estimates that civilian losses totaled 155,000 to 170,000 deaths , representing nearly 10 percent of the total population . Starting in the early 1880s , Spain
had also suppressed an independence movement in the Philippines , which was intensifying . In effect , Spain was now fighting two wars , a heavy burden on its
economy . In 1896 it turned down offers in secret negotiations by the United States to buy Cuba from Spain . Maceo was killed December 7 , 1896 , in Havana
province while returning from the west .
</item 20>
=== END ITEM id=e951051690a02daa ===

=== ITEM id=9b475a5e7d74060c ===
Gold sentences and facts:
Sentence 0: "Empty Orchestra" is the fourth episode of the third series of the British dark comedy anthology television programme "Inside No. 9".
  Fact 0.0: 'Empty Orchestra' is the fourth episode of the third series of Inside No. 9.
  Fact 0.1: Inside No. 9 is a British dark comedy anthology television programme.
Sentence 1:  Written by Steve Pemberton and Reece Shearsmith and directed by Guillem Morales, the episode first aired on 7 March 2017, on BBC 2.
  Fact 1.0: 'Empty Orchestra' was written by Steve Pemberton.
  Fact 1.1: 'Empty Orchestra' was written by Reece Shearsmith.
  Fact 1.2: 'Empty Orchestra' was directed by Guillem Morales.
  Fact 1.3: 'Empty Orchestra' first aired on 7 March 2017.
  Fact 1.4: 'Empty Orchestra' first aired on BBC 2.
Sentence 2:  The episode is set in a karaoke booth, and follows a group of work colleagues—Greg (Shearsmith), Fran (Sarah Hadland), Connie (Tamzin Outhwaite), Janet (Emily Howlett) and Duane (Javone Prince)—celebrating the promotion of Roger (Pemberton).
  Fact 2.0: The episode 'Empty Orchestra' is set in a karaoke booth.
  Fact 2.1: The episode 'Empty Orchestra' follows a group of work colleagues.
  Fact 2.2: The work colleague Greg is shown as Shearsmith.
  Fact 2.3: The work colleague Fran is shown as Sarah Hadland.
  Fact 2.4: The work colleague Connie is shown as Tamzin Outhwaite.
  Fact 2.5: The work colleague Janet is shown as Emily Howlett.
  Fact 2.6: The work colleague Duane is shown as Javone Prince.
  Fact 2.7: The colleagues are celebrating the promotion of Roger.
  Fact 2.8: Roger is shown as Pemberton.
Sentence 3:  Since coming to national notice playing Melanie Owen in the BBC One soap opera "EastEnders" from 1998 until 2002, she has since starred in both theatre and television productions, including army series "Red Cap" and crime drama "New Tricks".
  Fact 3.0: The performer described in this sentence came to national notice playing Melanie Owen in the BBC One soap opera EastEnders from 1998 until 2002.
  Fact 3.1: The performer has since starred in theatre productions.
  Fact 3.2: The performer has since starred in television productions.
  Fact 3.3: The performer has starred in the army series Red Cap.
  Fact 3.4: The performer has starred in the crime drama New Tricks.

Retrieved items:
<item 1>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 1>

<item 2>
Rebecca Forstadt
Rebecca Lynn Forstadt (born December 16, 1953), also known as Reba West, is an American voice actress, best known for playing young female roles in various
animated series.

 After studying theater at Orange Coast College, in Costa Mesa, California, Forstadt began her acting career by working at Knott's Berry Farm's Bird Cage
Theater, performing melodramas, often as the damsel in distress character.

 Later, she went to Hollywood where she worked as a wardrobe mistress on such television shows as "The White Shadow" and "Hill Street Blues", as well as for the
film "S.O.B.".

 She also spent several years doing live theater in the Los Angeles area.

 Most notably, she won some recognition for her portrayal of the character Josette in the world premiere of Eugène Ionesco's "Tales for People Under 3 Years of
Age" at the Stages Theatre Center in 1982.

 She starred in several low-budget movies such as "Mugsy's Girls", with Ruth Gordon and Laura Branigan, and "Round Numbers" with Kate Mulgrew, Samantha Eggar,
and Shani Wallis.
</item 2>

<item 3>
Dominic West
Dominic Gerard Francis Eagleton West (born 15 October 1969) is an English actor, director, and musician.

 He is best known for playing Jimmy McNulty in "The Wire", and won the British Academy Television Award for Best Actor at the 2012 British Academy Television
Awards for portraying serial killer Fred West in "Appropriate Adult".

 He stars as Noah Solloway on the Showtime drama series "The Affair", for which he has received a Golden Globe nomination.
</item 3>

<item 4>
Melanie Owen
Melanie Jane "Mel" Owen (also Healy and Beale) is a fictional character from the BBC soap opera "EastEnders", played by Tamzin Outhwaite.

 She appeared from 19 October 1998 to 12 April 2002 when Outhwaite opted to leave the role.

 Mel was introduced by executive producer Matthew Robinson and became a prominent character during her tenure in the soap.
</item 4>

<item 5>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 5>

<item 6>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 6>

<item 7>
7 Seconds (film)
7 Seconds is a 2005 American crime film directed by Simon Fellows, starring Wesley Snipes and Tamzin Outhwaite.

 The film was released on Direct-to-DVD in the United States on June 28, 2005.

 The title refers to the timers at the beginning of the film, which are set at 00:07 (7 seconds).
</item 7>

<item 8>
Paradox (TV series)
Paradox is a 2009 British science fiction police drama, starring Tamzin Outhwaite as Detective Inspector Rebecca Flint.

 Written by Lizzie Mickery and produced by Clerkenwell Films for the BBC, it was filmed and set in Manchester, England.
</item 8>

<item 9>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 9>

<item 10>
Allison Miller
Allison Miller (born September 2, 1985) is an American actress.

 She is best known for playing Michelle Benjamin on the NBC series "Kings", Skye Tate on the Fox series "Terra Nova", and Carrie on the NBC series "Go On".

 She starred as Laura Larson on the Syfy television series "Incorporated".
</item 10>

<item 11>
Tamzin Outhwaite
Tamzin Maria Outhwaite ( ; born 5 November 1970) is a British actress from London.

 Since coming to national notice playing Melanie Owen in the BBC One soap opera "EastEnders" from 1998 until 2002, she has since starred in both theatre and
television productions, including army series "Red Cap" and crime drama "New Tricks".
</item 11>

<item 12>
Red Cap (TV series)
Red Cap is a British television drama series, produced by Stormy Pictures for the BBC and broadcast on BBC One.

 A total of thirteen episodes were broadcast over the course of two series, beginning with a feature-length pilot on December 28, 2001.

 The series follows the investigations and personal relationships of a British Army Special Investigation Branch unit of the Royal Military Police based in
Germany.

 The series initially focused on lead character, Sergeant Jo McDonagh (Tamzin Outhwaite), who was nicknamed McDoughnut, but later series played out as more of
an ensemble piece, with several notable characters coming to prominence.

 A number of fictional regiments were featured in the series, including the Bedford Light Infantry, the Royal Cumbrian Fusiliers, the Wessex Regiment and the
Derbyshire Light Infantry.
</item 12>

<item 13>
Betty Ann Davies
Betty Ann Davies (24 December 1910 – 14 May 1955) was a British stage and film actress active from the 1920s to the 1950s.

 She died young in 1955 aged 44 following an operation.

 Miss Davies made her first stage appearance at the Palladium in a revue in 1924.

 The following year she joined Cochran's Young Ladies in revues such as "One Dam Thing After Another" and "This Year of Grace".

 Betty Ann Davies enjoyed a long and distinguished West End career which included "The Good Companions" 1934, "Morning Star" 1942, and "Blithe Spirit" 1943.

 Her outstanding stage triumph was in the role of Blanche du Bois, which she took over from Vivien Leigh, in the original West End production of " A Streetcar
Named Desire".

 Miss Davis appeared in 38 films, and was active in TV at the time of her death.

 She left one son Brook Blackford.
</item 13>

<item 14>
Cold Comfort (Inside No. 9)
"Cold Comfort" is the fourth episode of the second series of the British dark comedy anthology television programme "Inside No. 9".

 The episode, which was written and directed by Steve Pemberton and Reece Shearsmith, was first broadcast on 16 April 2015 on BBC Two.

 Most of "Cold Comfort" is composed of a stream from a fixed camera on the desk of Andy, the protagonist, with smaller pictures on the side of the screen, in
the style of a CCTV feed.

 "Cold Comfort" was filmed over two and a half days in Twickenham, and was, like "A Quiet Night In" from "Inside No. 9"'s first series, highly experimental.

 It was Pemberton and Shearsmith's directorial debut.
</item 14>

<item 15>
Out of Control (2002 film)
Out of Control is a 2002 British television film written and directed for BBC by Dominic Savage.

 It stars Tamzin Outhwaite as Shelley Richards, an impoverished single mother whose son, Dean (Danny Young), is involved in a string of crimes that lead to his
incarceration in a young offenders institute (YOI).

 David Morrissey plays prison warden Mike, who tries to keep Dean out of trouble but has difficultly watching him all the time.

 After continuous bullying at the YOI, Dean is no longer able to cope and makes a fatal decision.

 It is the third in a loose trilogy of films by Savage about social deprivation, following "Nice Girl" (2000) and "When I Was Twelve" (2001).
</item 15>

<item 16>
Vital Signs (TV series)
Vital Signs is a British television drama series airing on ITV from 2006.

 It stars Tamzin Outhwaite as a supermarket check-out operator who decides to become a doctor.

 The series co-stars William Beck, Fraser Ayres, Eve Best, Claudie Blakley, Lucinda Dryzek, Beth Goddard, Alfie Hunter, Brooke Kinsella, Harry Lloyd, Peter Rnic
and Steven Waddington.

 The filming of the show is based in numerous London hospitals and medical schools; predominantly the show has been shot in St George's Hospital and Medical
School.
</item 16>

<item 17>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 17>

<item 18>
Radio Cape Cod
Radio Cape Cod is a 2008 film directed and produced by Andrew Silver.

 It stars Tamzin Outhwaite as a radio interviewer coming to terms with the loss of her husband and a new love entering her life.

 She also must cope with her teenage daughter, played by Tamzin Merchant, who is experiencing her first love.

 The film also stars O. T. Fagbenle.

 The film won several festival awards.
</item 18>

<item 19>
John Altman (actor)
John Clarkson Stewart (born 2 March 1952), known as John Altman, is an English actor and singer, perhaps best known for playing "Nasty" Nick Cotton in the
popular BBC soap opera "EastEnders".

 He was among the show's original cast members appearing in the very first episode in February 1985 and appeared on the show on and off as a recurring
character.

 His character was killed off in the 30th anniversary episode of the show which aired in February 2015.

 Altman has also appeared in several other television series and appeared in many stage productions.

 In 2010 he became the new frontman of the band Heavy Metal Kids following the death of former frontman Gary Holton in 1985.
</item 19>

<item 20>
Empty Orchestra
"Empty Orchestra" is the fourth episode of the third series of the British dark comedy anthology television programme "Inside No. 9".

 Written by Steve Pemberton and Reece Shearsmith and directed by Guillem Morales, the episode first aired on 7 March 2017, on BBC 2.

 The episode is set in a karaoke booth, and follows a group of work colleagues—Greg (Shearsmith), Fran (Sarah Hadland), Connie (Tamzin Outhwaite), Janet (Emily
Howlett) and Duane (Javone Prince)—celebrating the promotion of Roger (Pemberton).

 Rebekah Hinds also stars.
</item 20>
=== END ITEM id=9b475a5e7d74060c ===

=== ITEM id=0cc85398f6c324ae ===
Gold sentences and facts:
Sentence 0: Keisuke Kuwata (桑田 佳祐 , Kuwata Keisuke , born February 26, 1956) is a Japanese multi-instrumentalist, singer-songwriter, and frontman for the Southern All Stars, as well of his own solo band, the Kuwata band.
  Fact 0.0: Keisuke Kuwata's name is written 桑田 佳祐 (Kuwata Keisuke).
  Fact 0.1: Keisuke Kuwata was born February 26, 1956.
  Fact 0.2: Keisuke Kuwata is a Japanese multi-instrumentalist.
  Fact 0.3: Keisuke Kuwata is a Japanese singer-songwriter.
  Fact 0.4: Keisuke Kuwata is frontman for the Southern All Stars.
  Fact 0.5: Keisuke Kuwata has his own solo band, the Kuwata band.
Sentence 1: Moya Brennan, born Máire Ní Bhraonáin (] ), also known as Máire Brennan (born 4 August 1952), is an Irish folk singer, songwriter, harpist, and philanthropist.
  Fact 1.0: Moya Brennan was born Máire Ní Bhraonáin.
  Fact 1.1: Moya Brennan is also known as Máire Brennan.
  Fact 1.2: Moya Brennan was born 4 August 1952.
  Fact 1.3: Moya Brennan is an Irish folk singer.
  Fact 1.4: Moya Brennan is an Irish songwriter.
  Fact 1.5: Moya Brennan is an Irish harpist.
  Fact 1.6: Moya Brennan is an Irish philanthropist.

Retrieved items:
<item 1>
Kelly Metzger
Kelly Metzger is a Canadian voice and theater actress, born in Edmonton and based in Vancouver, British Columbia.

 After making her debut in the title role of "Anne of Green Gables", she performed on the stage with several Vancouver based theatrical companies.

 After this, she began a career in voice acting.

 Among her more noted voice acting roles are the English voice of Sayu Yagami in the anime series based on the "Death Note" manga, the character of Buttercup in
"Powerpuff Girls Z", the voice of Spitfire in "" (excluding the episode "Sonic Rainboom", where she was voiced by Nicole Oliver), the voice of Nya in the
Cartoon Network series "", and the voice of Sugar Sprinkles and Kora Dixon in "Littlest Pet Shop".

 She also voiced Makena in "".

 Metzger also does the singing voice of the character Gloriosa Daisy in the 2016 film "".
</item 1>

<item 2>
Two Horizons
Two Horizons is the fifth solo album by Irish singer Moya Brennan.

 It is her first full-length release under the name "Moya Brennan", as opposed to "Máire Brennan".

 The album was predominantly recorded in her home studio in Dublin and was nominated for a Grammy award.

 The album was recorded between 2002–2003 and first became available on 23 October 2003.

 It is also Brennan's first non-Christian album since her 1993 recording Misty Eyed Adventures.

 It is the most successful of her solo albums to date and the second to be Grammy-nominated.
</item 2>

<item 3>
Óró – A Live Session
Óró – A Live Session is a music album by Irish musician Máire Brennan, now known as "Moya Brennan".

 Just before the start of the German tour, Moya and her band recorded a "live session" album to have available for fans on the tour.

 She's tried to recreate some of the live feel with the band in the studio covering many of the songs she plays (and was about to play) in concert.

 The album will become more widely available subsequently, but originally was released in 2005.
</item 3>

<item 4>
Keisuke Kuwata
Keisuke Kuwata (桑田 佳祐 , Kuwata Keisuke , born February 26, 1956) is a Japanese multi-instrumentalist, singer-songwriter, and frontman for the Southern All
Stars, as well of his own solo band, the Kuwata band.

 He has also done significant amount of scoring music for films.

 He went to Aoyama Gakuin University.
</item 4>

<item 5>
Bruce Yonemoto
Bruce Yonemoto (born 1949) is a Japanese-American multimedia artist.

 His work has been recognized by the National Endowment for the Arts, the American Film Institute, The Rockefeller Foundation, the Maya Deren Award for
Experimental Film and Video, and a mid-career survey show at the Japanese American National Museum, in addition to major solo exhibitions at the
InterCommunication Center in Tokyo, the Institute of Contemporary Art the University of Pennsylvania, and the Kemper Museum in Kansas City, MO.

 Yonemoto was featured in the 2002 Corcoran Gallery Bienniel, in Washington D.C. Yonemoto was also a recipient of the Creative Capital Visual Arts Award in
2008.
</item 5>

<item 6>
Heather Watson
Heather Miriam Watson (born 19 May 1992) is a British tennis player and a Wimbledon Mixed Doubles Champion.

 She is a former British No.1 and current British No. 2 behind Johanna Konta.
</item 6>

<item 7>
2014 Monterrey Open – Doubles
Tímea Babos and Kimiko Date-Krumm were the defending champions, but chose not to participate together.

 Babos played alongside Olga Govortsova, while Date-Krumm teamed up with Karolína Plíšková.

 The two teams were scheduled to meet in the semifinals, but Date-Krumm withdrew with a right leg injury.

<br>
</item 7>

<item 8>
My Match Is a Makin'
My Match Is A Makin' (English translation of opening track title) is a music album by Irish musicians Moya Brennan and Cormac de Barra.

 This is Moya's eighth studio album to be released.

 It was released on 14 April 2010 exclusively to concert goers on her Spring 2010 tour of the Netherlands.

 The album was re-released to a wider audience under the title Voices & Harps.
</item 8>

<item 9>
Keiko Utoku
Keiko Utoku (宇徳敬子 , "Utoku Keiko" , born April 7, 1967 in Izumi, Kagoshima, Japan) is a Japanese singer and songwriter under UK Sweet label.Keiko made first
debut with chorus part in band B.B.Queens then joined with J-pop female band Mi-Ke from 1991 to 1993, before starting a solo career.

 As a child, Utoku listened to a lot of music, including music made by Momoe Yamaguchi.

 She has written and sung many songs, such as "Wasurenagusa", and Sonic the Hedgehog fans remember her for her vocal work in the original version of the Sonic
CD video game's opening and closing themes in Japan and Europe, "Sonic – You Can Do Anything" and "Cosmic Eternity – Believe In Yourself" in 1993.

 In addition, she also provided Sonic's vocals in the game.

 At recent dates, she has released 15 singles, 5 digital singles, 4 studio albums, 1 mini and 2 best albums.
</item 9>

<item 10>
An Irish Christmas
An Irish Christmas is a music album by Irish musician Moya Brennan.

 According to Moya, the idea for the album first came to her some time ago: "I've been involved in number of other people's Christmas projects in recent years,"
explains Moya, "but I wanted to capture a truly Celtic Christmas feeling."

 "It's always important to bring the meaning of Christmas to the fore.

 It is the essence of what I believe in and the album offers both celebration and reflection on that familiar theme."
</item 10>

<item 11>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 11>

<item 12>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 12>

<item 13>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 13>

<item 14>
Kaze Hikaru
Kaze Hikaru (Japanese: 風光る , lit.

 "Shining Wind") is a Japanese manga series written and illustrated by Taeko Watanabe.

 Set in the "bakumatsu" period, the series follows Tominaga Sei, a young girl who poses as a boy named Kamiya Seizaburo so she can join the Mibu-Roshi (Special
Police; later known as the Shinsengumi).

 She befriends her sensei, Okita Sōji, who discovers her secret.
</item 14>

<item 15>
Jane Henschel
Jane Henschel (born 2 March 1952) is an American operatic mezzo soprano.

 Henschel, who was born in Wisconsin, studied at the University of Southern California, and then pursued further studies in Germany, where she has made her
home.

 Her numerous opera appearances include Baba the Turk in Igor Stravinsky's "The Rake’s Progress" with Glyndebourne Festival Opera, the Saito Kinen Festival
Matsumoto, and the Salzburg festival; Brangäne in Richard Wagner’s "Die Walküre" with Paris Opéra and the Los Angeles Opera; the Principessa in Giacomo
Puccini’s "Suor Angelica" with conductor Riccardo Chailly and the Royal Concertgebouw Orchestra; Blanche de la Force in Francis Poulenc’s "Dialogues des
Carmélites" in Amsterdam; Kostelnicka Buryjovka in Leoš Janáček’s "Jenůfa" under Seiji Ozawa in Japan; and the Kabanicka in Janáček’s "Katya Kabanova" at the
Salzburg Festival among others.
</item 15>

<item 16>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 16>

<item 17>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 17>

<item 18>
No One Talks
"No One Talks" was the first commercial single taken from Grammy award-winning singer, Moya Brennan's album "Signature" released the same year.

 This was Moya's first single available to download from more than one online shop.

 The B-side to the single, the traditional Gaelic song "Éirigh Suas a Stóirín (Rise Up My Love)" was previously only available on the Germany-only album "Óró -
A Live Session".

 The cover shows a photograph by Mella Travers.
</item 18>

<item 19>
Moya Brennan
Moya Brennan, born Máire Ní Bhraonáin (] ), also known as Máire Brennan (born 4 August 1952), is an Irish folk singer, songwriter, harpist, and philanthropist.

 She is the older sister of Enya and Brídín Brennan.

 She began performing professionally in 1970 when her family formed the band Clannad, and is considered as the "First Lady of Celtic Music".

 Moya released her first solo album in 1992 called "Máire", a successful venture.

 She has been nominated for two Grammys and has won an Emmy Award.

 She has recorded music for several soundtracks, including "Titanic", "To End All Wars" and "King Arthur".
</item 19>

<item 20>
Koi Kaze
Koi Kaze (Japanese: 恋風 , lit.

 "Love Wind") is a Japanese manga series written and illustrated by Motoi Yoshida.

 It premiered in the September 2001 issue of "Evening" and ran for 29 chapters until its conclusion in the October 2004 issue.

 The individual chapters were collected and published in five "tankōbon" volumes by Kodansha.

 The series tells of the love affair that develops between 27-year-old Koshiro, and his 15-year-old sister, Nanoka.
</item 20>
=== END ITEM id=0cc85398f6c324ae ===
