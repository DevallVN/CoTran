
class CaroGame:
    """Ban co 15 x 15: 0 la o trong, 1 va 2 la hai phe choi.

    Tu 5 quan lien tiep tro len la thang, ke ca khi bi chan hai dau.
    Toa do dung chi so tu 0 den 14. Chi dat quan qua place_piece().
    """

    def __init__(self):
        self.size = 15
        self.reset()

    def reset(self):
        """Xoa ban co va ket qua, dua luot choi ve phe 1."""
        self.board = [
            [0 for col in range(self.size)]
            for row in range(self.size)
        ]

        self.current_player = 1
        self.winner = None
        self.is_draw = False

    def _is_valid_position(self, row, col):
        # bool cung la int trong Python, nhung khong phai toa do hop le.
        return (
            type(row) is int
            and type(col) is int
            and 0 <= row < self.size
            and 0 <= col < self.size
        )

    def is_valid_move(self, row, col, player):
        """Kiem tra nuoc di ma khong thay doi trang thai game."""
        # Khong cho danh khi van co da ket thuc
        if self.winner is not None or self.is_draw:
            return False

        # Kiem tra phe choi
        if type(player) is not int or player not in (1, 2):
            return False

        # Kiem tra luot
        if player != self.current_player:
            return False

        # Kiem tra gioi han ban co
        if not self._is_valid_position(row, col):
            return False

        # Kiem tra o trong
        if self.board[row][col] != 0:
            return False

        return True

    def get_legal_moves(self, player):
        """Tra ve tat ca toa do hop le cho phe choi, theo thu tu hang/cot."""
        return [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if self.is_valid_move(row, col, player)
        ]

    def place_piece(self, row, col, player):
        """Tra ve True neu dat duoc quan; nuoc sai khong doi trang thai.

        Chi chuyen luot neu van con tiep tuc. Khi thang/hoa, current_player
        van la phe vua dat quan cuoi cung.
        """
        if not self.is_valid_move(row, col, player):
            return False

        # Dat quan
        self.board[row][col] = player

        # Kiem tra chien thang
        if self.check_win(row, col):
            self.winner = player
            return True

        # Kiem tra hoa
        if self.check_draw():
            self.is_draw = True
            return True

        # Chuyen luot
        if self.current_player == 1:
            self.current_player = 2
        else:
            self.current_player = 1

        return True

    def check_win(self, row, col):
        """Kiem tra chuoi thang di qua o (row, col), khong doi trang thai."""
        if not self._is_valid_position(row, col):
            return False

        player = self.board[row][col]

        if player == 0:
            return False

        directions = [
            (1, 0),   # Doc
            (0, 1),   # Ngang
            (1, 1),   # Cheo xuong
            (1, -1)   # Cheo len
        ]

        for dr, dc in directions:
            count = 1

            # Dem theo hai chieu cua moi huong
            for step in (1, -1):
                r = row + dr * step
                c = col + dc * step

                while 0 <= r < self.size and 0 <= c < self.size:
                    if self.board[r][c] != player:
                        break

                    count += 1
                    r += dr * step
                    c += dc * step

            if count >= 5:
                return True

        return False

    def check_draw(self):
        """Kiem tra ban day va chua co winner do place_piece() ghi nhan."""
        # Khong tinh hoa neu da co phe thang
        if self.winner is not None:
            return False

        # Kiem tra tat ca cac o tren ban co
        for row in self.board:
            for cell in row:
                if cell == 0:
                    return False

        return True
